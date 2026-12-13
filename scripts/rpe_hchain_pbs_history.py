"""Read exact Q3 history from positively ended PBS independent packages.

Raw receipts and CAS bytes stay on PBS shared storage; no gateway or scientific
evaluation is needed. A successor may repartition whole fixed seed families.
"""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import hashlib
import json
import os
import stat
from pathlib import Path
import sys

from rpe_hchain_preparation_reuse import ended_pbs_preparation_part, read_ended_pbs_queue, read_ended_pbs_plan
from rpe_hchain_q3 import (Q3HistoryInputCache, declared_provider_contract, install_history_route,
                           request_inputs, same_prepared_inputs)
from trottertracks import rpe_method_optimizer as optimizer
from trottertracks.rpe_pbs_ledger import ledger_path
from trottertracks.rpe_hchain_adaptive_scope import AdaptiveCases
from trottertracks.rpe_hchain_mapper import family_key
from trottertracks.rpe_hchain_preparation_validation import compatible_fixed_plan
from trottertracks.rpe_q3_evaluation import compatible_provider_contract, same_q3_bounds
from trottertracks.rpe_q3_coordinator import verified_staged_result, _same_artifact
from trottertracks.rpe_q3_store import digest
from trottertracks.rpe_q3_certificate_removal import DIRECTORY, InvalidRemoval, verified_removal


def read(path):
    return json.loads(Path(path).read_bytes())


# Advance when the exact transfer checks or their file signature change.
# Unchanged gzip and archive signatures from these releases still identify
# the same checked bytes. A new archive changes the signature.
TRANSFER_CACHE_VALIDATOR = 'PBS_Q3_TRANSFER_BYTES_V1'
COMPATIBLE_TRANSFER_VALIDATORS = (
    '9ac962589211c68062b5fd4da8672b302c546ffca1d346457365a77ce4902c53',
    'd6fe57609da0eb4208ec211c39a7b8ba542cdb8d768dba37fe3480e5e8c76ce9',
    'dd80a1a81bb86ca1155db383140a98b2dbb5187b9c0664874d51b2552307f42d',
    '088ee355aca32a7122848639308b86ab09d00db7aeefb35795f671aeb856b294',
    '2c155f7335db4fd14460d6beaa40198879f32ed6f1cf6a2befbe9b9eddc45018',
    '100ea34b3069927f320ff6bf831c694b7c246d720be6a31b4b033572ae58d788',
)


class TransferValidationCache:
    """Disposable, current-RUN proof of earlier exact transfer-byte checks.

    A hit skips streaming the entire base64 transfer, not the ended-fleet,
    queue, request, route, charge or outcome checks. Directory membership,
    file identity and validator implementation must still agree.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.entries = {}
        self.archive_entry = None
        self.hits = self.misses = 0
        self.dirty = False
        self.validator = TRANSFER_CACHE_VALIDATOR
        self.cache_device = self.cache_mtime = None
        self.reference_device = self.reference_time = None
        try:
            # The current package's existing fixed ROUND was published
            # before this validation. Its filesystem timestamp supplies a
            # conservative cutoff without trusting the node's wall clock or
            # writing any timing marker into an ended predecessor.
            reference = (self.path.parent/'ROUND.json').stat()
            self.reference_device = reference.st_dev
            # ctime is assigned by the filesystem, unlike an explicitly
            # restored or future-dated mtime.
            self.reference_time = reference.st_ctime_ns
        except OSError:
            pass
        try:
            # Bind the freshness cutoff to the file we actually decoded.
            # Atomic replacement by another process cannot pair old entries
            # with the new file's timestamp.
            with self.path.open('rb') as stream:
                before = os.fstat(stream.fileno())
                saved = json.load(stream)
                info = os.fstat(stream.fileno())
            if ((before.st_size,before.st_mtime_ns,before.st_ctime_ns) ==
                    (info.st_size,info.st_mtime_ns,info.st_ctime_ns)
                    and saved.get('validator') in (
                        self.validator, *COMPATIBLE_TRANSFER_VALIDATORS)
                    and isinstance(saved.get('entries'), dict)):
                self.entries = saved['entries']
                self.cache_device, self.cache_mtime = info.st_dev, min(info.st_mtime_ns,info.st_ctime_ns)
        except (OSError, ValueError, TypeError, AttributeError):
            pass  # no usable cache: run the normal full validation

    @staticmethod
    def _signature(stage, job, *, accepted_completion=None):
        from trottertracks.rpe_saved_layout import DIAGNOSTICS
        from trottertracks.rpe_q3_retention import checked_hexz_transfer, retained_proofs
        newest = 0
        devices = set()
        def identity(path):
            nonlocal newest
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise ValueError('No cached verification for symlink')
            newest = max(newest, info.st_mtime_ns, info.st_ctime_ns)
            devices.add(info.st_dev)
            return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
                    info.st_mtime_ns, info.st_ctime_ns)
        # All entries count, including directories and the stage root.
        # Thus both in-place edits and added/removed names invalidate hits.
        try:
            retained = retained_proofs(stage, job)
            if accepted_completion is not None and checked_hexz_transfer(stage, job, accepted_completion, retained):
                proof, = retained.values()
                check = proof.transfer_check
                # The publication's own immutable frame/receipt check needs
                # neither a cache-file clock cutoff nor a second stat walk.
                return ('HEXZ:'+digest([check['snapshot'], check['archive']]), None, None)
            if stage.resolve() != stage or job.resolve() != job:
                return None
            staged = [(path.relative_to(stage).as_posix(), identity(path))
                      for path in stage.rglob('*')]
            archive_paths = {path for proof in retained.values() for path in (proof.marker, proof.blob)}
            staged.extend((str(path), identity(path)) for path in archive_paths)
            published = []
            for name in sorted(DIAGNOSTICS | {'REQUEST.json','PROCESS_RETURN.json','OUTCOME.json'}):
                try:
                    value = identity(job/name)
                except FileNotFoundError:
                    value = None
                published.append((name, value))
            signature = digest([str(job), identity(stage), identity(job), sorted(staged), published])
            return (signature, newest, next(iter(devices))) if len(devices)==1 else None
        except (OSError, ValueError):
            return None

    @staticmethod
    def _verify(stage, job, completion):
        return (all((stage/name).is_file() and _same_artifact(stage/name, job/name)
                    for name in ('PROCESS_RETURN.json','OUTCOME.json'))
                and verified_staged_result(stage, job, completion))

    def verify(self, stage, job, completion):
        before = self._signature(stage, job, accepted_completion=completion)
        return self._verify_with_signature(stage, job, completion, before)

    def _verify_with_signature(self, stage, job, completion, before):
        key = str(stage)
        expected = dict(completion=completion, signature=before[0] if before else None)
        self.archive_entry = None
        if before is not None and before[1] is None:
            # Already persisted with the archive. The current receipt can
            # bind its adopted outcome without adding a second large index.
            self.archive_entry = (key, expected)
            self.hits += 1
            return True
        # Both timestamps come from the same filesystem. Unlike a
        # worker's wall clock this is safe when PBS nodes disagree.
        stable = (before is not None and self.cache_device == before[2]
                  and self.cache_mtime is not None
                  and self.cache_mtime - before[1] >= 1_000_000_000)
        if stable and self.entries.get(key) == expected:
            self.hits += 1
            return True
        self.misses += 1
        if key in self.entries:
            self.entries.pop(key)
            self.dirty = True
        valid = self._verify(stage, job, completion)
        stable_before_validation = (before is not None and self.reference_device == before[2]
                                    and self.reference_time is not None
                                    and self.reference_time - before[1] >= 1_000_000_000)
        if valid and stable_before_validation and self._signature(stage, job) == before:
            self.entries[key] = expected
            self.dirty = True
        return valid

    def save(self):
        if not self.dirty or self.validator is None:
            return
        from trottertracks.rpe_q3_coordinator import atomic_json
        try:
            atomic_json(self.path, dict(validator=self.validator, entries=self.entries))
        except OSError:
            pass  # cache loss must not veto original evidence
        else:
            self.dirty = False
            try:
                info = self.path.stat()
                self.cache_device, self.cache_mtime = info.st_dev, min(info.st_mtime_ns,info.st_ctime_ns)
            except OSError:
                self.cache_device = self.cache_mtime = None


class PredecessorTransferValidationCache:
    """Borrow exact byte checks from settled ancestor/sibling cache files.

    The validator, completion, file signature, device and freshness cutoff
    are still independently checked for each hit. Never copy raw entries
    from another cache into a newly timestamped file without that check.
    """
    def __init__(self, path, previous=()):
        self.primary = TransferValidationCache(path)
        self._previous_paths = tuple(dict.fromkeys(map(Path, previous)))
        self._previous = None

    @property
    def previous(self):
        # A warm same-RUN restart already has the exact checks in primary;
        # do not reopen every ancestor cache unless an entry is missing.
        if self._previous is None:
            self._previous = []
            for candidate in self._previous_paths:
                try:
                    if candidate != self.primary.path and candidate.is_file():
                        cache = TransferValidationCache(candidate)
                        if cache.entries and cache.validator == self.primary.validator:
                            self._previous.append(cache)
                except OSError:
                    continue  # optional prior cache, never a start fence
        return self._previous

    @property
    def hits(self):
        return self.primary.hits

    @property
    def misses(self):
        return self.primary.misses

    def verify(self, stage, job, completion):
        primary = self.primary
        key = str(stage)
        if key in primary.entries:
            return primary.verify(stage, job, completion)
        signature = primary._signature(stage, job, accepted_completion=completion)
        if signature is not None and signature[1] is not None:
            expected = dict(completion=completion, signature=signature[0])
            for cache in self.previous:
                if (cache.entries.get(key) == expected and
                        cache.cache_device == signature[2] and cache.cache_mtime is not None
                        and cache.cache_mtime-signature[1] >= 1_000_000_000):
                    # An observed identity change during the recheck
                    # invalidates the hit, not just cache persistence.
                    if primary._signature(stage,job) != signature:
                        break
                    # Only persist entries older than the receiver's own
                    # fixed ROUND, with the same stability check as a miss.
                    if (primary.reference_device == signature[2] and
                            primary.reference_time is not None and
                            primary.reference_time-signature[1] >= 1_000_000_000):
                        if primary.entries.get(key) != expected:
                            primary.entries[key] = expected
                            primary.dirty = True
                    primary.hits += 1
                    return True
        return primary._verify_with_signature(stage, job, completion, signature)

    def save(self):
        self.primary.save()
        for proof in (getattr(self, 'adopted', None), getattr(self, 'sealed', None)):
            if proof is not None:
                proof.save()


def predecessor_transfer_cache(run, sources):
    run = Path(run)
    paths = [part/name for _,part,_,_ in sources for name in
             ('PBS_PREDECESSOR_TRANSFER_CACHE.json','PBS_RELEASE_TRANSFER_CACHE.json')]
    # Each sibling publishes its cache atomically; the cache is only advisory.
    try:
        paths.extend(p/'PBS_PREDECESSOR_TRANSFER_CACHE.json' for p in run.parent.iterdir()
                     if p != run and p.is_dir())
    except OSError:
        pass
    cache = PredecessorTransferValidationCache(run/'PBS_PREDECESSOR_TRANSFER_CACHE.json', paths)
    cache.adopted = AdoptedReceiptMemo(run/'PBS_PREDECESSOR_ADOPTED_CHECKS.json', cache.primary.validator)
    cache.sealed = PredecessorHistorySeal(run/'PBS_PREDECESSOR_HISTORY_SEAL.json')
    return cache


def check_predecessor_coverage(settings):
    """Verify the declared ended ancestry and started siblings on the PBS filesystem."""
    kinds = ('pbs_preparation_predecessors', 'pbs_q3_predecessors')
    def key(ref):
        return (Path(ref['session_directory']).resolve().parents[1], ref['package'])
    references = {kind: {key(ref) for ref in settings.get(kind, ())} for kind in kinds}
    verify_prep = bool(settings.get('reuse_preparation_leaves') or references[kinds[0]])
    parent = settings.get('pbs_continuation_parent')
    declared = [ref for kind in kinds for ref in settings.get(kind, ())]
    visited = set()
    for ref in ([parent] if parent else []) + declared:
        namespace, _ = key(ref)
        if namespace in visited:
            continue
        visited.add(namespace)
        part = ended_pbs_preparation_part(ref)
        profile = read(Path(ref['session_directory'])/'SPEC.json')['profile']['pbs']
        source = profile['offline_plan']
        plan = read_ended_pbs_plan(source, session=ref['session_directory'])
        old = plan.get('round', {}).get('hchain', {})
        # Preparation-only reuse can legitimately point to another study.
        if not compatible_fixed_plan(old, settings):
            if ref is parent:
                raise ValueError('Continuation parent belongs to a different scientific plan')
            continue
        for category in kinds:
            if category == kinds[0] and not verify_prep:
                continue
            missing = {key(r) for r in old.get(category, ())} - references[category]
            if missing:
                raise ValueError('Missing ancestor in '+category+': '+str(sorted(missing)))
        for package in plan['packages']:
            sibling = part.parent/package['id']
            queue = ledger_path(sibling, write=False)
            required = set()
            if queue.is_file():
                with read_ended_pbs_queue(queue) as db:
                    for (method,) in db.execute('SELECT DISTINCT method FROM jobs'):
                        required.add(kinds[0] if method.startswith('PREPARATION:') else kinds[1])
            elif any((sibling/name).exists() for name in ('jobs','worker','PROGRESS.jsonl','ROUND_RESULT.json')):
                raise ValueError('Started predecessor package has no queue: '+str(sibling))
            if (sibling/'ADAPTIVE_CASES.json').is_file():
                required.add(kinds[1])
            for category in required:
                if category == kinds[0] and not verify_prep:
                    continue
                if (namespace, package['id']) not in references[category]:
                    raise ValueError('Missing started package in '+category+': '+str(sibling))


def migrated_h2_q3_source(previous, plan, settings):
    """Check the fixed source of an H2 shot-grid migration independently of old prices."""
    from trottertracks.rpe_hchain_scope import fixed_plan

    migration = plan.get('h2_q3_predecessor') or {}
    if (not migration or plan['scope']['system'] != 'H2'
            or previous.get('plan', {}).get('sha256') != migration['plan_sha256']):
        return None
    _, old = fixed_plan(previous)
    def evaluation_contract(fixed):
        return {key: val for key, val in (fixed.get('provider_contract') or {}).items()
                if key != 'startup_source_files'}

    if (old['scope']['system'] != 'H2' or old['scope']['scaled_shots'].get('h2_mk_expansion') is not True
            or old['owner'] != migration['owner']
            or evaluation_contract(old) != evaluation_contract(plan)
            or any(old[key] != plan[key] for key in ('binding', 'target', 'compiler'))
            or old['scope']['h'] != plan['scope']['h']):
        raise ValueError('Prior H2 Q3 conditions differ from the migrated PLAN')
    if not same_spectral_setting(previous, settings, plan, old):
        raise ValueError('Previous H2 grid has a different fixed signal policy')
    return old


def same_spectral_setting(previous, current, plan, previous_plan=None):
    # The legacy preparation CLI selects its spectral engine only for explicit true.
    old = previous.get('spectral_signals', False)
    new = current.get('spectral_signals', False)
    if type(old) is not bool or type(new) is not bool or old is not new:
        return False
    if previous_plan is not None:
        from trottertracks.rpe_hchain_signal import DEFAULT_SIGNAL_BACKEND
        previous_backend = previous_plan.get('signal_backend', DEFAULT_SIGNAL_BACKEND)
        current_backend = plan.get('signal_backend', DEFAULT_SIGNAL_BACKEND)
        if json.dumps(previous_backend, sort_keys=True) != json.dumps(current_backend, sort_keys=True):
            return False
        if old and ('signal_backend' in previous_plan) != ('signal_backend' in plan):
            return False  # Only the legacy command actually passes --spectral-signals.
    if ('spectral_signals' in previous) == ('spectral_signals' in current):
        return True
    return 'signal_backend' not in plan and 'signal_backend' not in (previous_plan or plan)


def scoped_q3_predecessor(previous, settings, plan, sha256):
    from trottertracks.rpe_hchain_scope import fixed_plan

    declared = plan.get('q3_predecessor') or {}
    if (sha256 != declared.get('plan_sha256') or sha256 != previous.get('plan', {}).get('sha256')
            or previous.get('provider_source') != settings.get('provider_source')):
        raise ValueError('Previous PBS Q3 package differs from the declared fixed SOURCE')
    _, old = fixed_plan(previous)
    if (old['owner'] != declared['owner']
            or any(old[key] != plan[key] for key in ('binding', 'target', 'compiler'))
            or not compatible_provider_contract(plan['binding'], old.get('provider_contract'),
                                                plan.get('provider_contract'))
            or old['scope']['h'] != plan['scope']['h']):
        raise ValueError('Previous PBS Q3 package has different evaluation inputs')
    # A retained signal packet must still use the old fixed signal recipe
    # and the complete original schedule of that exact case.
    if not same_spectral_setting(previous, settings, plan, old):
        raise ValueError('Previous PBS Q3 package has a different fixed signal policy')
    return old


def legacy_h2_contract(settings, plan):
    """The old H2 grid's own fixed contract, read from its declared ended package."""
    legacy = plan['h2_q3_predecessor']
    for ref in settings.get('pbs_q3_predecessors', ()):
        path = ended_pbs_preparation_part(ref)/'ROUND.json'
        if path.is_file():
            old = read(path)['hchain']
            if (old.get('plan') or {}).get('sha256') == legacy['plan_sha256']:
                return migrated_h2_q3_source(old, plan, settings).get('provider_contract')
    raise ValueError('The old H2 grid package is not a declared predecessor')


def predecessors(settings, plan, worker, *, evaluation_policy=None, selected_seed_ids=None):
    """Check ownership, science and the original whole-family checkpoint."""
    active_seeds = None if selected_seed_ids is None else set(selected_seed_ids)
    seen = set()
    legacy_contract = []
    for ref in settings.get('pbs_q3_predecessors', ()):
        part = ended_pbs_preparation_part(ref)
        if part in seen:
            continue
        seen.add(part)
        # Empty/unstarted packages have no scientific state.
        if not (part/'ROUND.json').is_file():
            if (ledger_path(part, write=False)).exists() or (part/'ADAPTIVE_CASES.json').exists():
                raise ValueError('Previous PBS package is missing its fixed ROUND')
            continue
        old = read(part/'ROUND.json')['hchain']
        migrated = ref.get('price_independent_plan_sha256')
        legacy_grid = plan.get('h2_q3_predecessor') or {}
        prior_plan = plan.get('q3_predecessor') or {}
        own_generation = False
        if legacy_grid and prior_plan:
            # Two earlier H2 generations: the old grid and the PLAN migrated
            # from it. The package's own fixed PLAN selects the check.
            generation = (old.get('plan') or {}).get('sha256')
            if generation == legacy_grid.get('plan_sha256'):
                migrated = None
            elif generation == prior_plan.get('plan_sha256'):
                migrated = prior_plan['plan_sha256']
            elif generation is not None and generation == (settings.get('plan') or {}).get('sha256'):
                # An earlier RUN of this PLAN. It is checked as the same PLAN.
                migrated, own_generation = None, True
            else:
                raise ValueError('Previous PBS Q3 package belongs to neither declared H2 PLAN')
        migration = (scoped_q3_predecessor(old, settings, plan, migrated) if migrated
                     else migrated_h2_q3_source(old, plan, settings))
        if migration is None and (any(old.get(k) != settings.get(k) for k in
                       ('provider_source', 'adaptive_kappa', 'adaptive_shots',
                        'adaptive_price_calibration'))
                or not same_spectral_setting(old, settings, plan)
                or not compatible_fixed_plan(old, settings, current_plan=plan)):
            raise ValueError('Previous PBS Q3 package has different scientific conditions')
        ids = set(old['case_ids'])
        seed_plan = migration if migrated else plan
        seeds = [c for c in seed_plan['cases'] if c['id'] in ids]
        if {c['id'] for c in seeds} != ids:
            raise ValueError('Previous PBS Q3 package has different seed scope')
        if migration is not None and not migrated:
            old_cases = {case['id']: case for case in migration['cases']}
            if any(case != old_cases.get(case['id']) for case in seeds):
                raise ValueError('Previous H2 Q3 schedules differ from the migrated seeds')
        adaptive = None
        if old.get('adaptive_kappa') and any(c['method']=='PR_DF' for c in seeds):
            adaptive = AdaptiveCases(seed_plan, seeds, worker, part/'ADAPTIVE_CASES.json',
                                     old['plan']['sha256'], preserve_seed=bool(old.get('legacy')))
        elif (part/'ADAPTIVE_CASES.json').exists():
            raise ValueError('Unexpected adaptive checkpoint in previous PBS package')
        if migrated:
            current_cases = {case['id']: case for case in plan['cases']}
            selected = current_cases.keys() if active_seeds is None else active_seeds
            charge_seeds = ids.intersection(selected)
            matching = {case['id']: case['rounds'] for case in seeds
                        if case['id'] in charge_seeds and case == current_cases[case['id']]}
            # The migrated H2 PLAN ran its retained cases on routes owned by
            # the old grid. Its own RUN accepted those, so they stay usable.
            # Those routes keep the old grid's contract, as in its own package.
            owners, contracts = [migration['owner']], {}
            if legacy_grid and migration.get('h2_q3_predecessor') == legacy_grid:
                owners.append(legacy_grid['owner'])
                if not legacy_contract:
                    legacy_contract.append(legacy_h2_contract(settings, plan))
                contracts[legacy_grid['owner']] = legacy_contract[0]
            ref = dict(ref, q3_owner=migration['owner'], q3_route_owners=owners, matching_q3_cases=matching,
                       q3_charge_seed_ids=charge_seeds, q3_evaluation_policy=evaluation_policy,
                       **({'q3_route_contracts': contracts} if contracts else {}))
        elif migration is not None:
            if legacy_grid and not legacy_contract:
                legacy_contract.append(migration.get('provider_contract'))
            ref = dict(ref, h2_q3_owner=migration['owner'], h2_q3_contract=migration.get('provider_contract'))
        elif own_generation:
            # That RUN also ran Q3 on the routes it retained from both earlier
            # generations. They keep their owners and the old grid's contract.
            if not legacy_contract:
                legacy_contract.append(legacy_h2_contract(settings, plan))
            ref = dict(ref, q3_route_owners=[prior_plan['owner'], legacy_grid['owner']],
                       q3_route_contracts={legacy_grid['owner']: legacy_contract[0]})
        yield ref, part, seeds, adaptive


def protected_seed_ids(settings, plan, seeds, sources, extra, options):
    """Keep all candidate-bound evidence and charges under their original IDs."""
    import rpe_hchain_legacy as legacy
    _, history = legacy.checked(settings, plan)
    ids = {c['id'] for c in seeds}
    protected = set(history['cases'])
    protected.update(r['configuration_id'] for r in (*history['records'], *history['holds'], *extra))
    for key in ('prior_q3_holds','partition_prior_q3_holds'):
        protected.update(row['configuration_id'] for row in options.get(key, ()))
    if options.get('prior_run_dirs'):
        protected.update(ids)  # No ended-package candidate inventory for non-PBS sources.
    summary_sources = settings['legacy'].get('predecessor_run_dirs', ()) if legacy.summary_continuation(settings) else ()
    for location in summary_sources:
        parent = Path(location)
        for coverage in read(parent/'PBS_PARTITION_STATUS.json')['coverage'].values():
            protected.update(r['configuration_id'] for r in coverage.get('technical_q3_holds', ()))
        for marker in (parent/'distributed/pbs/offline-history/jobs').glob('*/*/IMPORTED.json'):
            try:
                protected.add(read(marker.with_name('REQUEST.json'))['configuration_id'])
            except (OSError,ValueError,KeyError,TypeError):
                # The summary importer handles incomplete imports separately.
                # Without a candidate ID, retain every seed under its old owner.
                protected.update(ids)
                break
    owners = []
    for ref, part, _, old in sources:
        if old is not None and 'q3_owner' not in ref:
            for wave in old.waves:
                for case in wave:
                    owner = old.aliases.get(case['id'])
                    if owner in ids:
                        owners.append(owner)
        if 'q3_charges' in ref:
            # Includes zero-charge technical holds. recover() rechecks the
            # complete inventory against the ended queue before execution.
            protected.update(ref['q3_charges'])
            continue
        queue = ledger_path(part, write=False)
        if queue.is_file():
            with read_ended_pbs_queue(queue) as db:
                protected.update(cid for cid, in db.execute(
                    "SELECT DISTINCT json_extract(request,'$.configuration_id') FROM jobs WHERE method='PR_DF'"))
    return list(dict.fromkeys([*owners, *(c['id'] for c in seeds if c['id'] in protected)]))


def restore_adaptive(plan, seeds, worker, path, settings, sources, *, protected_seeds=None):
    """Repartition only entire families. Retain physical alias representatives."""
    result = AdaptiveCases(plan, seeds, worker, path, settings['plan']['sha256'],
                           preserve_seed=bool(settings.get('legacy')), protected_seeds=protected_seeds)
    families = set(result.families)
    changed = False
    inherited_ids = set()
    for ref, _, _, old in sources:
        # A new PLAN may reuse accepted evidence for exact fixed cases.
        # Its adaptive frontier starts from its own declared scope.
        if old is None or 'q3_owner' in ref:
            continue
        for wave in old.waves:
            missing = []
            for case in wave:
                if family_key(case) not in families:
                    continue
                inherited_ids.add(case['id'])
                if case['id'] in result.ids:
                    existing = next(c for c in result.cases if c['id']==case['id'])
                    if existing != case:
                        raise ValueError('Conflicting adaptive predecessor case')
                elif path.is_file():
                    raise ValueError('Existing adaptive checkpoint omits inherited case')
                else:
                    result._add(case)
                    missing.append(case)
                if result.aliases.get(case['id']) != old.aliases.get(case['id']):
                    raise ValueError('Adaptive predecessor physical alias changed')
            if missing:
                result.waves.append(missing)
                changed = True
    if changed:
        result.save()
    return result, all(c['id'] in inherited_ids for wave in result.waves for c in wave)


class AdoptedReceiptMemo:
    """Small proof index, not a second copy of historical Q3 results.

    The exact adopted bounds remain in the original ended SQLite ledger.
    Reuse requires both the existing transfer-signature hit and the identical
    original ADOPT event/request. A missing, obsolete or oversized index is
    just a cache miss. No historical records are modified.
    """
    MAX_BYTES = 32 * 1024**2
    VERSION = 'PBS_Q3_ADOPTED_RECEIPT_V1'
    COMPATIBLE = (
        '320629e48932ee1e6376b6295f8215999e697670a4032ad12e470998f50f825b',
        '7eba24edf09c32ee4c64c81a340ed3ed69f096f4c21f8a3513783c90a70f0d29',
        'ce1ddbd26c307e1756763d49c24258427502ba9913048295d62db53fb6c45410',
        'f9a5abd724bb6d62ff1415d1fbabf9cc17eb5fbd1a663a135c21e1261305b03f',
        '71d61152521b984695171d79450468ffe4435437d1eccc463b5a82408c93ff1a',
        '2f4bc1f5cd24bd4f32658c4a9a270b784e0ed8e44b4beaf08f937b4cc027b4d0',
    )

    def __init__(self, path, transfer_validator):
        self.path = Path(path)
        self.validator = digest([transfer_validator, self.VERSION]) if transfer_validator else None
        self.entries = {}
        self.hits = 0
        self.dirty = False
        try:
            if self.validator is None or self.path.stat().st_size > self.MAX_BYTES:
                return
            saved = read(self.path)
            allowed = (self.validator, *self.COMPATIBLE) if transfer_validator == TRANSFER_CACHE_VALIDATOR else (
                self.validator,)
            if saved.get('validator') in allowed and isinstance(saved.get('entries'), dict):
                self.entries = saved['entries']
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    def save(self):
        if not self.dirty or self.validator is None:
            return
        from trottertracks.rpe_q3_coordinator import atomic_json
        value = dict(validator=self.validator, entries=self.entries)
        if len(json.dumps(value, indent=2).encode()) + 1 > self.MAX_BYTES:
            return
        try:
            atomic_json(self.path, value)
            self.dirty = False
        except OSError:
            pass


# Raise whenever the accepted-history rules elided by a sealed import change.
# tests/test_rpe_hchain_q3_route.py pins the sources this version vouches for.
# The optional Zstandard tiers (gzipped transfers and per-member archives,
# and their hexadecimal-digit HEXZ forms) preserve the exact existing
# completion bytes, so they do not change the acceptance rules or stale an
# existing seal. Likewise the 0x integers of new PBS RUN reports (a42657):
# _same_bound_pair reads decimal text unchanged and only also accepts 0x text.
HISTORY_SEAL_VERSION = 'hchain-pbs-history-seal-v11'


class PredecessorHistorySeal:
    """Content-keyed proof that an ended predecessor's history passed every check.

    The key is the ended ledger's Q3 rows (request, attempt and completion
    digests and the original ADOPT summaries), its retry charges and terminal
    holds, the package and the successor's seed scope. It contains no device,
    inode or timestamp, so it remains valid when the same RUN resumes on
    another node. A hit replaces only the per-receipt transfer, outcome and
    identity rereads with the ledger's own ADOPT summaries; the request,
    scope, route, charge and conflict checks still run. Any mismatch,
    missing, obsolete or unreadable seal is a miss and the strict path runs.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.entries = {}
        self.hits = self.misses = 0
        self.dirty = False
        try:
            saved = read(self.path)
            if saved.get('version') == HISTORY_SEAL_VERSION and isinstance(saved.get('entries'), dict):
                self.entries = saved['entries']
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    def lookup(self, part, key):
        if self.entries.get(str(part)) == key:
            self.hits += 1
            return True
        self.misses += 1
        return False

    def store(self, part, key):
        if self.entries.get(str(part)) != key:
            self.entries[str(part)] = key
            self.dirty = True

    def save(self):
        if not self.dirty:
            return
        from trottertracks.rpe_q3_coordinator import atomic_json
        try:
            atomic_json(self.path, dict(version=HISTORY_SEAL_VERSION, entries=self.entries))
            self.dirty = False
        except OSError:
            pass  # a lost seal only means the next start runs the strict path


def _history_seal_key(db, part, cases, seed_ids, retry, holds, adoption_query):
    """Digest of the ended ledger content that determines this package's history."""
    try:
        h = hashlib.sha256(json.dumps([HISTORY_SEAL_VERSION, str(part), sorted(seed_ids),
                                       digest(sorted(cases, key=lambda c: c['id']))]).encode())
        h.update(json.dumps(sorted(retry.items()), default=str).encode())
        h.update(json.dumps(sorted(holds.items()), sort_keys=True, default=str).encode())
        for fields in db.execute(adoption_query):
            h.update(json.dumps(fields).encode() + b'\n')
        return h.hexdigest()
    except (TypeError, ValueError, KeyError):
        return None


def _adopted_summary(raw):
    if raw is None:
        return None
    try:
        result = json.loads(raw, parse_int=optimizer._outcome_int).get('accepted_summary')
        if (isinstance(result, dict) and result.get('status') in (optimizer.PASS, optimizer.FAIL, 'INCONCLUSIVE')
                and result.get('MSE_lower') is not None and result.get('MSE_upper') is not None):
            return result
    except (ValueError, TypeError, AttributeError):
        pass
    return None


def _same_bound_pair(first, second):
    """Conservatively match exact rational operands, with no new arithmetic."""
    def integer(value):
        if type(value) is int:
            return value
        if isinstance(value, str):
            from trottertracks.rpe_kappa_schedule import exact_int
            return exact_int(value)
        raise ValueError('Not an exact integer')

    def pair(value):
        if isinstance(value, dict):
            return integer(value['numerator']), integer(value['denominator'])
        return integer(value), 1

    try:
        a, b = pair(first), pair(second)
        return a[1] > 0 and a == b
    except (KeyError, ValueError, TypeError):
        return False


def _adopted_binding(cache, key, request_sha, raw):
    if cache is None or not isinstance(raw, str) or request_sha is None:
        return None
    primary = cache.primary if type(cache) is PredecessorTransferValidationCache else cache
    entry = None
    if type(primary) is TransferValidationCache:
        archive = primary.archive_entry
        entry = archive[1] if archive is not None and archive[0] == key else primary.entries.get(key)
    if not isinstance(entry, dict):
        return None
    return dict(transfer=entry, request_sha=request_sha, adoption_sha=hashlib.sha256(raw.encode()).hexdigest())


def _accepted_receipt(stage, folder, request, jid, completion, transfer_cache,
                      *, adopted_raw=None, request_sha=None, adopted_entry=None, check_removal=True):
    """The original exact receipt checks, independent of the SQLite cursor."""
    key = str(stage)
    proof = None
    removed = check_removal and verified_removal(stage, folder, completion)
    # An existing transfer validation hit is needed before reading a memo.
    # In particular, cached source identities cannot authorize new bytes.
    prechecked = False
    if not removed and adopted_entry is not None and adopted_raw is not None:
        prior_hits = transfer_cache.hits
        if not transfer_cache.verify(stage, folder, completion):
            raise ValueError('Previous PBS Q3 accepted transfer digest differs')
        prechecked = True
        binding = _adopted_binding(transfer_cache, key, request_sha, adopted_raw)
        summary = _adopted_summary(adopted_raw)
        if (transfer_cache.hits > prior_hits and binding is not None and isinstance(adopted_entry, dict)
                and adopted_entry.get('binding') == binding and summary is not None
                and isinstance(adopted_entry.get('route'), str)
                and isinstance(adopted_entry.get('identity_sha'), str)):
            return dict(request_id=jid, route=adopted_entry['route'], status=summary['status'],
                        MSE_lower=summary['MSE_lower'], MSE_upper=summary['MSE_upper'],
                        _identity_sha=adopted_entry['identity_sha']), adopted_entry

    if read(folder/'REQUEST.json') != request:
        raise ValueError('Previous PBS Q3 published request differs')
    if removed:
        valid = True
    elif transfer_cache is None:
        for name in ('OUTCOME.json','PROCESS_RETURN.json'):
            if not (stage/name).is_file() or not _same_artifact(stage/name, folder/name):
                raise ValueError('Previous PBS Q3 accepted transfer is missing: '+jid)
        valid = verified_staged_result(stage, folder, completion)
    else:
        valid = prechecked or transfer_cache.verify(stage, folder, completion)
    if not valid:
        raise ValueError('Previous PBS Q3 accepted transfer digest differs')
    process = read(folder/'PROCESS_RETURN.json')
    outcome, source = optimizer.job_outcome(folder)
    if (process.get('returncode') != 0 or process.get('signal') is not None
            or outcome.get('request_id') != jid or outcome.get('status') not in
            (optimizer.PASS, optimizer.FAIL, 'INCONCLUSIVE') or outcome.get('MSE_lower') is None
            or outcome.get('MSE_upper') is None):
        raise ValueError('Previous PBS Q3 has a non-reusable outcome: '+jid)
    # Only an original direct outcome can be summarized by this proof.
    # Collected replacements continue to require the ordinary full checks.
    if not removed and adopted_raw is not None and source == folder/'OUTCOME.json':
        binding = _adopted_binding(transfer_cache, key, request_sha, adopted_raw)
        summary = _adopted_summary(adopted_raw)
        try:
            matches = (binding is not None and summary is not None and isinstance(outcome.get('route'), str)
                       and outcome.get('identity') is not None and summary['status'] == outcome['status']
                       and all(_same_bound_pair(summary[k], outcome[k]) for k in ('MSE_lower','MSE_upper')))
        except (ValueError, TypeError, KeyError, ArithmeticError):
            matches = False
        if matches:
            # No duplicated exact bounds: record only the validation relation.
            proof = dict(binding=binding, route=outcome['route'], identity_sha=digest(outcome['identity']))
            outcome = dict(outcome, MSE_lower=summary['MSE_lower'], MSE_upper=summary['MSE_upper'])
    # Preserve the old helper interface for callers without memo support.
    return (outcome, proof) if adopted_raw is not None else outcome


def _private_receipt_cache(cache, key):
    """Share only immutable snapshots; each concurrent check owns its entry.

    Keep the existing TransferValidationCache validator and on-disk format
    intact, so installing this release does not invalidate warm caches.
    """
    primary = cache.primary if type(cache) is PredecessorTransferValidationCache else cache
    private = copy(primary)
    private.entries = {key: primary.entries[key]} if key in primary.entries else {}
    private.hits = private.misses = 0
    private.dirty = False
    if type(cache) is PredecessorTransferValidationCache:
        wrapped = copy(cache)
        wrapped.primary = private
        # Read older cache files at most once, on the caller thread. The
        # borrowed snapshots are read-only during the receipt checks.
        if key not in private.entries:
            wrapped._previous = cache.previous
        return wrapped
    return private


def _merge_receipt_cache(cache, private, key):
    primary = cache.primary if type(cache) is PredecessorTransferValidationCache else cache
    checked = private.primary if type(private) is PredecessorTransferValidationCache else private
    primary.hits += checked.hits
    primary.misses += checked.misses
    if checked.dirty:
        if key in checked.entries:
            primary.entries[key] = checked.entries[key]
        else:
            primary.entries.pop(key, None)
        primary.dirty = True


def _ordered_receipts(rows, part, holds, transfer_cache, *, removals=None):
    """Overlap independent shared-FS reads; return in the exact ledger order.

    The SQLite cursor, charge/hold handling, CAS input cache and route
    installation remain on the caller thread. The small read-ahead window is
    for metadata latency, not a scientific worker allocation. A failed
    check still raises before any later receipt is used or cache saved.
    """
    def arguments(row):
        seed_id, request, folder, state, attempt, completion, charge, jid = row[:8]
        if state == 'ACCEPTED' and attempt and completion and jid not in holds:
            return (part/'distributed/transfers'/jid/attempt, folder, request, jid, completion)
        return None

    if type(transfer_cache) not in (TransferValidationCache, PredecessorTransferValidationCache):
        for row in rows:
            args = arguments(row)
            try:
                result = (_accepted_receipt(*args, transfer_cache,
                                            check_removal=removals is None or row[7] in removals)
                          if args else None)
            except InvalidRemoval as error:
                result = error
            yield row, result
        return

    memo = getattr(transfer_cache, 'adopted', None)

    def collect(pending):
        row, future, private, key = pending
        if future is None:
            return row, None
        try:
            outcome = future.result()
        except InvalidRemoval as error:
            return row, error
        _merge_receipt_cache(transfer_cache, private, key)
        if memo is not None and len(row) > 8 and row[8] is not None:
            outcome, proof = outcome
            if '_identity_sha' in outcome:
                memo.hits += 1
            if memo.entries.get(key) != proof:
                if proof is None:
                    memo.entries.pop(key, None)
                else:
                    memo.entries[key] = proof
                memo.dirty = True
        return row, outcome

    # Independent PBS startup is dominated by serial shared-filesystem
    # latency. Use the existing controller metadata resource estimate, with
    # a bounded NFS read window rather than one lane per historical receipt.
    lanes=getattr(transfer_cache,'reader_lanes',None)
    if lanes is None:
        lanes=4
        if os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION')=='1':
            from trottertracks.rpe_q3_resources import controller_metadata_workers
            try:
                lanes=min(32,controller_metadata_workers(concurrent_producers=4))
            except (OSError,ValueError,TypeError,KeyError):
                pass  # Advisory sizing failure must not block exact history.
        transfer_cache.reader_lanes=lanes
    window = deque()
    with ThreadPoolExecutor(max_workers=lanes, thread_name_prefix='pbs-history-read') as pool:
        try:
            for row in rows:
                args = arguments(row)
                if args:
                    key = str(args[0])
                    private = _private_receipt_cache(transfer_cache, key)
                    options = (dict(adopted_raw=row[8], request_sha=row[9],
                                    adopted_entry=memo.entries.get(key))
                               if memo is not None and len(row) > 8 and row[8] is not None else {})
                    if removals is not None and row[7] not in removals:
                        options['check_removal'] = False
                    window.append((row, pool.submit(_accepted_receipt, *args, private, **options), private, key))
                else:
                    window.append((row, None, None, None))
                if len(window) >= 2*lanes:
                    yield collect(window.popleft())
            while window:
                yield collect(window.popleft())
        finally:
            for _, future, _, _ in window:
                if future is not None:
                    future.cancel()


def raw_history(part, seeds, adaptive, *, repaired_attempts=None, input_cache=None, transfer_cache=None):
    """Read the authoritative queue and original published receipts, not exports."""
    cases = adaptive.physical_cases if adaptive else seeds
    by_id = {c['id']: c for c in cases}
    seed_ids = {c['id'] for c in seeds}
    seed_by_family = {}
    for c in seeds:
        seed_by_family.setdefault(family_key(c), c['id'])
    queue = ledger_path(part, write=False)
    if not queue.is_file():
        if repaired_attempts:
            raise ValueError('Repaired validation has no predecessor queue')
        if (part/'jobs').exists():
            raise ValueError('Previous PBS Q3 jobs have no queue')
        return
    inputs = Q3HistoryInputCache() if input_cache is None else input_cache
    with read_ended_pbs_queue(queue,bulk=True) as db:
        retry = {}
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone():
            retry = dict(db.execute("SELECT job_id,sum(json_extract(detail,'$.charged')) FROM events "
                                    "WHERE event='Q3_TECHNICAL_REQUEUED' GROUP BY job_id"))
        from trottertracks.rpe_q3_recovery import Q3_LEDGER_METHODS, coverage_holds, validation_hold
        # A covering method index is cheap to scan, even if preparation
        # requests make up most of the ledger pages. Retain unknown methods
        # here so they still go through the original scope checks.
        holds = {r['job_id']: r for r in coverage_holds(part, db)} if db.execute(
            f"SELECT 1 FROM jobs WHERE method IN ({Q3_LEDGER_METHODS}) AND state IN ('UNKNOWN','ACCEPTED') LIMIT 1").fetchone() else {}
        for jid, requested in (repaired_attempts or {}).items():
            held = holds.get(jid)
            if (not held or not validation_hold(held['reason']) or
                    requested != {k: held[k] for k in ('attempt_id','request_sha256','reason')}):
                raise ValueError('Repaired validation does not match the held attempt: '+jid)
        # Only the actual ended-ledger ADOPT event is used; never a copied
        # report or a new summary store. Old queues without such events fall
        # back to the existing original-receipt path.
        memo = getattr(transfer_cache, 'adopted', None)
        with_adoption = memo is not None and memo.validator is not None and db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone()
        adopted = ('j.adopted_epoch' if any(c[1] == 'adopted_epoch' for c in db.execute('PRAGMA table_info(jobs)'))
                   else 'NULL')
        columns = 'j.method,j.job_id,j.state,j.request,j.request_sha256,j.attempt_id,j.completion_sha256'
        scoped = f"WHERE j.rowid IN (SELECT rowid FROM jobs WHERE method IN ({Q3_LEDGER_METHODS})) ORDER BY j.rowid"
        if with_adoption:
            query = ("WITH adopted AS (SELECT job_id,max(rowid) AS event_row FROM events "
                     "WHERE event='ADOPT' GROUP BY job_id) "
                     f"SELECT {columns},e.detail,{adopted} "
                     "FROM jobs j LEFT JOIN adopted a ON j.job_id=a.job_id LEFT JOIN events e ON e.rowid=a.event_row "
                     + scoped)

        else:
            query = f'SELECT {columns},NULL,{adopted} FROM jobs j ' + scoped

        # A seal from an earlier strict import can replace receipt rereads.
        # Imported verdicts require ADOPT summaries. Repaired validations
        # always take the strict path.
        seal = getattr(transfer_cache, 'sealed', None)
        seal_key = None
        if seal is not None and with_adoption and not repaired_attempts:
            seal_key = _history_seal_key(db, part, cases, seed_ids, retry, holds, query.replace(
                'j.request,', '', 1))
        sealed = seal_key is not None and seal.lookup(part, seal_key)
        sealable = seal_key is not None and not sealed

        def rows():
            for fields in db.execute(query):
                method, jid, state, data, sha, attempt, completion = fields[:7]
                adopted_raw, adopted_epoch = fields[7:]
                charge = retry.get(jid, 0)
                if state in ('QUEUED','CANCELLED') and not charge and not attempt:
                    continue
                request = json.loads(data)
                cid = request['configuration_id']
                if (cid not in by_id or by_id[cid]['method'] != method or request['method'] != method
                        or digest(request) != sha or request['request_id'] != jid or Path(jid).name != jid):
                    raise ValueError('Previous PBS Q3 request outside its exact package')
                deferred = (adopted_epoch is None
                            and (request.get('origin') or {}).get('defer_until_selected') is True)
                seed_id = cid if cid in seed_ids else seed_by_family[family_key(by_id[cid])]
                folder = part/'jobs'/method/jid
                yield seed_id, request, folder, state, attempt, completion, charge, jid, adopted_raw, sha, deferred
        # A settled predecessor's removal index is a directory of attempts,
        # read once per part. An inaccessible index falls back to point checks.
        try:
            with os.scandir(part/DIRECTORY) as entries:
                removals = {entry.name for entry in entries}
        except FileNotFoundError:
            removals = set()
        except OSError:
            removals = None
            sealed = sealable = False

        def sealed_receipts(rows):
            for row in rows:
                state, attempt, completion, jid = row[3], row[4], row[5], row[7]
                summary = None
                if state == 'ACCEPTED' and attempt and completion and jid not in holds and not row[-1]:
                    if jid in removals:
                        stage = part/'distributed/transfers'/jid/attempt
                        try:
                            summary = _accepted_receipt(stage, row[2], row[1], jid, completion, None)
                        except InvalidRemoval as error:
                            summary = error
                    else:
                        summary = _adopted_summary(row[8])
                        if summary is None:
                            raise ValueError('Sealed PBS Q3 history lost its ADOPT summary: '+jid)
                yield row, summary

        resolved = {}
        receipts = (sealed_receipts(rows()) if sealed else
                    _ordered_receipts(rows(), part, holds, transfer_cache, removals=removals))
        for row, outcome in receipts:
            seed_id, request, folder, state, attempt, completion, charge, jid, adopted_raw, _, deferred = row
            cid = request['configuration_id']
            if state in ('QUEUED', 'CANCELLED') and attempt is None and completion is None:
                if read(folder/'REQUEST.json') != request:
                    raise ValueError('Previous PBS Q3 published request differs')
                # The previous attempt is already archived and charged. There
                # is no current owner or scientific verdict to adopt.
                yield seed_id, request, None, None, charge
                continue
            if jid in holds:
                h = holds[jid]
                code = validation_hold(h['reason'])
                repaired = code if jid in (repaired_attempts or {}) else None
                if repaired:
                    if read(folder/'REQUEST.json') != request:
                        raise ValueError('Repaired validation request differs: '+jid)
                    if state == 'ACCEPTED':
                        stage = part/'distributed/transfers'/jid/attempt
                        verify = TransferValidationCache._verify if transfer_cache is None else transfer_cache.verify
                        if not verify(stage, folder, completion):
                            raise ValueError('Repaired validation lacks its accepted receipt: '+jid)
                yield seed_id, request, None, dict(h, parent_directory=str(folder),
                    technical_recovery=not code or repaired is not None, repaired_validation=repaired,
                    legacy_terminal=True), h['technical_attempt_charge']+h['technical_retry_charges']
                continue
            if state != 'ACCEPTED' or not attempt or not completion:
                raise ValueError('Previous PBS Q3 still has unsettled or non-reusable evidence: '+jid)
            if isinstance(outcome, InvalidRemoval):
                sealable = False
                print(f'Q3_HISTORY_RECEIPT_SKIPPED {jid}: {outcome}', file=sys.stderr)
                yield seed_id, request, None, None, 1+charge
                continue
            # CAS references are transport-only; install the exact original JSON.
            route = dict(request['route'])
            read_inline = inputs.inline
            if sealed:
                # The identity was proved by the sealed strict import. Only
                # the exact inline route is rebuilt, once per prepared bundle.
                if route.get('input_storage') == 'HCHAIN_Q3_CAS_V1':
                    refs = route['configurations'][cid]
                    key = (cid, json.dumps(refs, sort_keys=True))
                    if key not in resolved:
                        resolved[key] = {name: inputs.cas(part/'distributed/artifacts', name, item)[0]
                                         for name, item in refs.items()}
                    route.pop('input_storage')
                    route['configurations'] = {cid: resolved[key]}
                if deferred:
                    yield seed_id, dict(request, route=route), None, None, 1+charge
                    continue
                record = dict(configuration_id=cid,N_X=request['N_X'],N_Y=request['N_Y'],
                              status=outcome['status'],MSE_lower=outcome['MSE_lower'],MSE_upper=outcome['MSE_upper'],
                              source='ACCEPTED_CENTRAL_SUMMARY',job=str(folder),technical_retry_charges=charge)
                yield seed_id, dict(request, route=route), record, None, 1+charge
                continue
            if route.get('input_storage') == 'HCHAIN_Q3_CAS_V1':
                bundle, documents = {}, {}
                for name, item in route['configurations'][cid].items():
                    bundle[name], documents[name] = inputs.cas(part/'distributed/artifacts', name, item)
                route.pop('input_storage')
                route['configurations'] = {cid:bundle}

                def read_inline(name, _item):
                    return documents[name]
            exact = dict(request, route=route)
            expected_identity = request_inputs(exact, read_inline_input=read_inline)[-1]
            identity_matches = (digest(expected_identity) == outcome['_identity_sha']
                                if '_identity_sha' in outcome else outcome.get('identity') == expected_identity)
            if (outcome.get('route') != route['kind'] or not identity_matches) and '_identity_sha' in outcome:
                # A damaged advisory memo must not replace the original
                # verdict or hold an otherwise valid settled source.
                stage = part/'distributed/transfers'/jid/attempt
                memo = getattr(transfer_cache, 'adopted', None)
                if memo is not None:
                    memo.hits -= 1
                    if memo.entries.pop(str(stage), None) is not None:
                        memo.dirty = True
                outcome = _accepted_receipt(stage, folder, request, jid, completion, transfer_cache)
                identity_matches = outcome.get('identity') == expected_identity
            if outcome.get('route') != route['kind'] or not identity_matches:
                raise ValueError('Previous PBS Q3 accepted identity differs')
            if deferred:
                # Preserve every executed attempt in the successor's budget.
                # The completed verdict stays outside its selection history.
                yield seed_id, exact, None, None, 1+charge
                continue
            if sealable:
                # Seal only results whose verified bounds are the ledger's
                # own ADOPT summary, so a sealed import yields identical records.
                summary = _adopted_summary(adopted_raw)
                sealable = (summary is not None and all(outcome[k] == summary[k]
                                                        for k in ('status', 'MSE_lower', 'MSE_upper')))
            record = dict(configuration_id=cid,N_X=request['N_X'],N_Y=request['N_Y'],
                          status=outcome['status'],MSE_lower=outcome['MSE_lower'],MSE_upper=outcome['MSE_upper'],
                          source='ACCEPTED_CENTRAL_SUMMARY',job=str(folder),technical_retry_charges=charge)
            yield seed_id, exact, record, None, 1+charge
        if sealable:
            seal.store(part, seal_key)


def recover(plan, sources, rows, routes, expected, existing, *, seed_aliases=(), input_cache=None, transfer_cache=None):
    """Import exact accepted vectors and preserve previous charged attempts."""
    installed = {cid: rule for rules in routes.values() for rule in rules for cid in rule['configuration_ids']}
    def key(r): return r['configuration_id'], tuple(r['N_X']), tuple(r['N_Y'])
    known = {key(r):r for r in existing}
    records, holds, spent = [], [], Counter()
    inputs = Q3HistoryInputCache() if input_cache is None else input_cache
    from trottertracks.rpe_q3_evaluation import request_policy
    for ref, part, seeds, adaptive in sources:
        charges = Counter()
        matching_cases = ref.get('matching_q3_cases')
        migrated = matching_cases is not None
        charge_seeds = ref['q3_charge_seed_ids'] if migrated else ()
        for seed_id, request, record, hold, charge in raw_history(
                part, seeds, adaptive, repaired_attempts=ref.get('repaired_validation_attempts'),
                input_cache=inputs, **({'transfer_cache':transfer_cache} if transfer_cache is not None else {})):
            charges[seed_id] += charge
            cid, method = request['configuration_id'], request['method']
            if migrated:
                # PBS divides the remaining budget by fixed seed, including
                # attempts made on that seed's old adaptive cases.
                if seed_id in charge_seeds:
                    spent[method] += charge
                if cid not in matching_cases:
                    continue
            if cid in seed_aliases:
                if migrated:
                    continue
                raise ValueError('Previous PBS Q3 evidence belongs to an aliased candidate: '+cid)
            if cid not in rows:
                continue
            if not migrated:
                spent[method] += charge
            if migrated and request_policy(request) != ref['q3_evaluation_policy']:
                continue
            if hold is not None:
                if key(hold) not in known:
                    holds.append(hold)
                continue
            if record is None:  # charges from a retired attempt with no active owner
                continue
            route = request['route']
            old_h2_owner = ref.get('h2_q3_owner')
            source_owner = ref.get('q3_owner', old_h2_owner)
            if route['scope_owner'] in ref.get('q3_route_owners', ()):
                source_owner = route['scope_owner']
            if source_owner is not None:
                # Q3 depended on the saved raw means and shots. Its old
                # registered unit prices belong to a different lowering.
                if route['scope_owner'] != source_owner or route['binding'] != plan['binding']:
                    continue
                bundle = route['configurations'][cid]
                route = dict(route, price_independent=True, configurations={cid: {
                    key: bundle[key] for key in ('configuration', 'signal_packet')}})
                if migrated:
                    try:
                        _, signals, *_ = request_inputs(
                            dict(request, route=route, cost=None), expected_compiler=plan['compiler'],
                            read_inline_input=inputs.inline)
                    except (KeyError, ValueError, TypeError):
                        continue
                    if [row['candidate'] for row in signals] != matching_cases[cid]:
                        continue
            # Legacy preparation installs a verified, case-specific route
            # before PBS history is recovered. Its original owner is part
            # of the signal packet identity and may differ from the merged
            # plan owner. Require that exact installed owner and, below,
            # the same input hashes. An uninstalled case still requires the
            # fixed plan owner.
            owner = source_owner or (installed[cid]['scope_owner'] if cid in installed else plan['owner'])
            contract = ref.get('h2_q3_contract') if old_h2_owner is not None else plan.get('provider_contract')
            if route['scope_owner'] in ref.get('q3_route_contracts', {}):
                contract = ref['q3_route_contracts'][route['scope_owner']]
            if (route['binding'] != plan['binding'] or route['scope_owner'] != owner
                    or route['target_energy'] != plan['target']
                    or (contract and not compatible_provider_contract(plan['binding'], route.get('provider_contract'),
                        declared_provider_contract(plan['binding'], contract)))):
                raise ValueError('Previous PBS Q3 route differs from fixed scope')
            if cid in installed:
                if not same_prepared_inputs(cid, installed[cid], route):
                    if source_owner is not None:
                        continue
                    raise ValueError('Previous PBS Q3 prepared inputs conflict')
            else:
                locator = record['job']+'/REQUEST.json#signal_packet'
                installed[cid] = install_history_route(cid, method, route, locator, rows[cid], routes, expected)
            ident = key(record)
            if ident in known:
                if not same_q3_bounds(known[ident], record):
                    raise ValueError('Conflicting accepted PBS Q3 result')
            else:
                records.append(record);known[ident]=record
        if 'q3_charges' in ref and dict(charges) != ref['q3_charges']:
            raise ValueError('Previous PBS Q3 inventory charges differ from the queue')
    # An older repaired attempt cannot release a later hold on the same
    # vector, even when the supplied predecessor order is reversed.
    held_vectors = {key(h) for h in holds if not h.get('technical_recovery')}
    return records, [h for h in holds if key(h) not in known and
                     (not h.get('technical_recovery') or key(h) not in held_vectors)], dict(spent)


def release_transfer_cache(part, ended_sessions):
    """Reuse exact transfer-byte checks across settled same-RUN releases.

    The matched SESSION_END files are newer than this session's writes.
    Their shared-filesystem ctime, not a node's wall clock, allows the
    existing conservative transfer validator to persist current-run hits.
    """
    part = Path(part)
    cache = TransferValidationCache(part/'PBS_RELEASE_TRANSFER_CACHE.json')
    try:
        device = part.stat().st_dev
        ends = [Path(path).stat() for path in ended_sessions]
        times = [info.st_ctime_ns for info in ends if info.st_dev == device]
        if times:
            cache.reference_device, cache.reference_time = device, max(times)
    except OSError:
        pass  # no newer reference: keep ordinary validation
    return cache


def charge_inventory(part, *, accepted_validation_holds=None, transfer_cache=None):
    """Compact per-seed charges for planning a finite successor budget."""
    from trottertracks.rpe_hchain_scope import fixed_plan, provider_root
    from run_rpe_hchain_round import load_provider
    settings = read(part/'ROUND.json')['hchain']
    _, plan = fixed_plan(settings)
    seeds = [c for c in plan['cases'] if c['id'] in set(settings['case_ids'])]
    adaptive = None
    if settings.get('adaptive_kappa') and any(c['method']=='PR_DF' for c in seeds):
        _, worker = load_provider(provider_root(settings), plan.get('provider_contract'))
        adaptive = AdaptiveCases(plan,seeds,worker,part/'ADAPTIVE_CASES.json',
                                 settings['plan']['sha256'],preserve_seed=bool(settings.get('legacy')))
    charges = Counter()
    for cid, _, _, hold, amount in raw_history(part,seeds,adaptive,transfer_cache=transfer_cache):
        charges[cid] += amount
        if (accepted_validation_holds is not None and hold and hold['state'] == 'ACCEPTED'
                and not hold['technical_recovery']):
            fields = ('job_id', 'method', 'state', 'attempt_id', 'request_sha256', 'configuration_id',
                      'N_X', 'N_Y', 'reason', 'technical_retry_charges', 'technical_attempt_charge')
            accepted_validation_holds.append({field: hold[field] for field in fields})
    return dict(charges)
