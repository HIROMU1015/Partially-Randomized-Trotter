"""Connect the scoped H-chain round to the in-memory accepted index."""
import base64
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import run_rpe_hchain_round as rnd

from . import rpe_hchain_matched_price as matched
from . import rpe_hchain_prices as prices
from .rpe_hchain_adaptive_scope import AdaptiveCases
from .rpe_minimal_wave import TerminalAllFail, grid_exclusions, kappa_rows
from .rpe_hchain_price_wave import decide_price_groups
from .rpe_minimal_store import read
from .rpe_minimal_screen import comparison_group, pr_group


class Inputs:
    """Buffer round packets until the planner actually needs a new scientific key."""
    def __init__(self, root):
        self.root = root/'results/inputs'
        self.root.mkdir(exist_ok=True, parents=True)
        self.data = {}

    def missing(self, hashes):
        return set(hashes) - self.data.keys()

    def put(self, values):
        self.data.update(values)

    def publish(self):
        # An interrupted write must not expose a pending request or poison
        # another batch with the failed packet.
        values, self.data = self.data, {}
        for digest, text in values.items():
            if (self.root/digest).is_file():
                continue
            tmp = self.root/(digest+'.tmp')
            tmp.write_bytes(base64.b64decode(text))
            os.replace(tmp, self.root/digest)


class Cases(AdaptiveCases):
    def save(self):
        snapshot = self.planner.state['adaptive']
        if self.rule and not snapshot.get('adaptive_kappa_rule'):
            self.planner.record(adaptive=dict(snapshot, adaptive_kappa_rule=self.rule,
                                              adaptive_kappa_activation=self.activation))
        if len(self.waves) > len(snapshot['waves']):
            self.planner.record(new_waves=self.waves[len(snapshot['waves']):])


def terminal_upper(row):
    """Restore exact JSON integers at the packet boundary, leaving the index compact."""
    from .rpe_kappa_schedule import exact_int
    from .rpe_minimal_store import interval
    upper = interval(row)[1]
    if isinstance(upper, dict):
        return dict(upper, numerator=exact_int(upper['numerator']),
                    denominator=exact_int(upper['denominator']))
    return upper


class MatchedReceipts:
    """Read a shared calibration path under its original, verified probe role."""

    def __init__(self, provider, worker):
        self.provider, self.worker = provider, worker

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def receipt_counts(self, plan, cell, path, index):
        try:
            return self.provider.receipt_counts(plan, cell, path, index)
        except ValueError as error:
            if (str(error) != 'Scoped price receipt differs for candidate'
                    or cell.get('method') != 'PR' or cell.get('m') is None
                    or 'calibration_only' in cell or cell.get('q') not in (1, 2, 4)):
                raise
            # An adaptive round can coincide with an already paid same-R probe.
            # Rebuild the probe, never take the expected fields from the receipt.
            from .rpe_hchain_adaptive_price import samer_designs
            case = dict(method='PR_DF', rounds=[cell])
            anchors = samer_designs([case], cell['id'], self.worker)[0]['anchors']
            probe = next(x for x in anchors if x['q'] == cell['q'])
            if probe != dict(cell, m=None, calibration_only=True):
                raise
            return self.provider.receipt_counts(plan, probe, path, index)


def staged_profile(run):
    # The keeper copies only src/ and scripts/ to node scratch. All workers
    # use the pinned preparation release beside the shared RUN instead.
    return read(run.parent/'rev-f6453accdf4/transport/v2_adapter.json')


class Round:
    incremental = False
    samer = None
    stage1 = None
    terminal_allfail = None
    precision = None
    closing = None
    leader_prices = None
    all_failed = frozenset()

    def __init__(self, planner, search):
        self.planner, self.search = planner, search
        self.state, self.answers = planner.state, planner.answers
        self.root = planner.root
        self.artifact_cache = Inputs(self.root)
        self.settings = self.state['round']['hchain']
        # matched_price_wave adds matched_pr_price only to its own packets.
        # Adding the setting here changes the base calibration's PLAN digest.
        self.plan = dict(self.state['plan'])
        if 'adaptive_price_calibration' in self.settings:
            self.plan['adaptive_price_calibration'] = self.settings['adaptive_price_calibration']
        directory = self.settings.get('provider_directory') or planner.run['provider_directory']
        self.provider, self.worker = rnd.load_provider(
            Path(planner.run['price_root']) / directory, self.plan.get('provider_contract'))
        profiles = planner.run.get('preparation_profile', {}).get('preparation_profiles', ())
        self.adapters = {p['stage']:p['profile']['preparation_adapter_root'] for p in profiles}
        self.distributed = dict(finish_small_scaled_points=True, stage_adapter_roots=self.adapters)
        self.cases = {c['id']: c for c in self.state['cases']}
        saved = self.state['adaptive']
        # seed_ids is sorted for identity checks. The first physical owner
        # within a family must follow selected_plan's fixed case order.
        seed_ids = set(saved['seed_ids'])
        seed = [case for cid, case in self.cases.items() if cid in seed_ids]
        self.adaptive = Cases(self.plan, seed, self.worker, planner.events, saved['fixed_plan_sha256'],
                              snapshot=saved)
        self.adaptive.planner = planner
        if rule := planner.run.get('kappa_rule'):
            from .rpe_pbs_paths import adaptive_kappa_percent
            percent = adaptive_kappa_percent(dict(adaptive_kappa_rule=rule))
            self.adaptive.activate(rule, 'minimal', self.adaptive.redundant_midpoints(percent))
        self.fixed = dict(self.plan, cases=seed)
        self.started = False
        self.matched_pending = set()
        self.finalists = {}
        self.terminal_bounds = {}
        self.checks = []
        self.check_slots = None
        self.rebuild = True
        self.actions = []
        self.indexed = {k:dict(c, M=len(c['rounds'])-1) for k,c in self.cases.items()}
        policy = self.state.get('problem', {}).get('search', {}).get('scaled_shots', {})
        self.excluded = grid_exclusions(self.plan, policy,
                                        self.adaptive.search_cases, self.state['terminal_minima'])
        self.outputs, self.paid, self.seen = {}, set(), set()
        self.calibration = {}
        # The phase-1 runs have no direct price intervals or determination
        # revisions. Their allocation bounds are independent of competitors.
        self.incremental = (planner.run.get('molecule') in ('H6', 'H8')
                            and self.state.get('policy') is None and not self.state['direct'])
        self.price_groups, self.horizons = {}, {}
        self.linked, self.waiting_prices = set(), {}
        self.previous_leaders = {}
        self.cache, self.recovery, self.nonpositive = {}, {}, {}
        self.models = prices.PriceModels({}, None)
        self.proofs = {Path(path).stem: (path, model) for path, model in self.state['models'].items()
                       if Path(path).parent.name == 'price_models'}
        self.hashes = dict(self.state.get('model_hashes', {}))
        for cid, record in self.state.get('prices', {}).items():
            try:
                for method in record['methods'].values():
                    for axis in method['axes']:
                        proof = axis['price_evidence']
                        if isinstance(proof, dict) and 'path' in proof:
                            self.hashes[proof['path']] = proof['sha256']
            except Exception as exc:
                self.planner.issue('price', cid, exc)
        for path, data in self.state['models'].items():
            if data.get('status') == 'VALIDATED' and data.get('prediction') in self.state['models']:
                self.cache[Path(path).parent.name] = dict(data, path=path, sha256=self.hashes.get(path),
                    models=self.state['models'][data['prediction']]['models'])
        self.rows = {}
        self.budgets = dict.fromkeys(self.settings['batch_sizes'], True)
        self.observed = set()
        self.dependencies = ()
        self.index(self.answers.rows.values())
        self.samer = None
        if self.incremental and planner.run.get('h68_stage1'):
            from .rpe_minimal_h68 import StageOne
            if (saved['fixed_plan_sha256'] == planner.run.get('fixed_plan_sha256')
                    and policy.get('grid') and not policy.get('adaptive_bounds')
                    and not policy.get('adaptive_boundaries') and not policy.get('compare_paper')
                    and (self.plan.get('phase2_policy') or {}).get('mode') != 'APPLY'):
                self.stage1 = StageOne(self, planner.run['h68_stage1'])
                if planner.run.get('precision'):
                    from .rpe_minimal_precision import Precision
                    self.precision = Precision(self, planner.run['precision'])
                    self.precision.restore()
                    if 'diagnostic_adapter' in planner.run['precision']:
                        try:
                            from .rpe_minimal_h68_closing import H68Closing
                            self.closing = H68Closing(self)
                        except Exception as exc:
                            planner.issue('closing','initial',exc)
        if planner.run.get('samer_price') and planner.run['molecule'] == 'H4':
            from .rpe_minimal_samer import SameR
            from .rpe_scaled_shots import EPSILON
            screening = self.settings.get('phase1_screening') or {}
            if ('TERMINAL' in screening.get('actions', ()) and self.state.get('policy') is not None
                    and screening.get('plan_sha256') == saved['fixed_plan_sha256'] == planner.run.get('fixed_plan_sha256')
                    and self.state['problem']['accuracy']['epsilon_E_decimal'] == str(EPSILON)
                    and policy.get('grid') and not policy.get('adaptive_bounds')
                    and not policy.get('adaptive_boundaries') and not policy.get('compare_paper')
                    and (self.plan.get('phase2_policy') or {}).get('mode') != 'APPLY'):
                self.terminal_allfail = TerminalAllFail(self)
            self.samer = SameR(self)
            if planner.run.get('leader_price'):
                from .rpe_minimal_leaders import LeaderPrices
                self.leader_prices = LeaderPrices(self, planner.run['leader_price'])
            if self.terminal_allfail and planner.run.get('precision'):
                from .rpe_minimal_precision import Precision
                self.precision = Precision(self, planner.run['precision'])
                self.precision.restore()
                if self.precision.config.get('closing') and self.leader_prices:
                    from .rpe_minimal_closing import Closing
                    self.closing = Closing(self)

    def index(self, rows):
        for row in rows:
            for name in row.get('outputs', ()):
                stage = row['kind'].split(':')[-1]
                if name.startswith('prices/') and name.endswith('.json'):
                    cell, i = Path(name).stem.rsplit('-', 1)
                    self.seen.add((stage, cell, int(i)))
                    if row['outcome_status'] == 'PREPARATION_COMPLETE':
                        self.paid.add((cell, int(i)))
                if row['outcome_status'] == 'PREPARATION_COMPLETE':
                    self.outputs[name] = row

    def _user_stop_requested(self):
        return False

    def submit_preparation(self, request, **options):
        spec = request['preparation']
        if spec['stage'] in ('compile', 'audit') and 'price_source' in self.planner.run:
            spec['source'] = self.planner.run['price_source']
        self.artifact_cache.publish()
        return self.answers.offer(request, dependencies=self.dependencies)

    def price_progress(self, provider, plan, run, design, *, allow_extra):
        cap, first, calibration = matched.initial_look(provider, plan, design)
        def available(cell, index):
            return (cell['id'], index) in self.paid
        self.dependencies = ()
        missing = matched.missing_paths(calibration, 'compile', available)
        if missing:
            return dict(status='WAITING_FOR_CALIBRATION'), missing
        q9 = design['holdout']
        self.dependencies = list({self.outputs[f"prices/{c['id']}-{i}.json"]['key']
                                  for c, indices in calibration for i in indices})
        validation = matched.missing_paths([(q9, range(first))], 'audit', available)
        if not (validation and 'inherited_inputs' in self.planner.run) and not any(
                   self.outputs[f"prices/{cell['id']}-{i}.json"].get('ended')
                   for cell in [*design['anchors'], *design['adaptive_holdouts']]
                   for i in range(cap) if available(cell, i)):
            # A proposals-only snapshot has no access to inherited files. An
            # executable RUN must freeze its forecast before even the first
            # audit, including when every calibration receipt was inherited.
            if not validation:
                self.observed.add((self.worker.group_key(q9), design['matched_R']))
            return dict(status='WAITING_FOR_VALIDATION' if validation else 'INHERITED'), validation
        for cell in [*design['anchors'], *design['adaptive_holdouts']]:
            for i in range(cap):
                if available(cell, i):
                    self.link_price(cell, i)
        if self.stage1 and self.planner.run.get('molecule') == 'H6':
            provider = MatchedReceipts(provider, self.worker)
        result, work = matched.progress(provider, plan, run, design, allow_extra=allow_extra)
        if result.get('path'):
            path = result['path']
            decision = read(Path(path))
            forecast = decision['prediction']
            if path not in self.state['models']:
                self.planner.record(models={path:decision, forecast:read(Path(forecast))},
                                    model_hashes={path:result['sha256']})
        return result, work

    def link_price(self, cell, index):
        name = f"prices/{cell['id']}-{index}.json"
        self.link(name)
        events = name[:-5]+'.events.json.xz'
        if events in self.outputs:
            self.link(events)

    def link(self, name):
        if self.incremental and name in self.linked:
            return
        target = self.root/name
        target.parent.mkdir(exist_ok=True, parents=True)
        try:
            target.symlink_to(Path(self.outputs[name]['directory'])/'artifacts'/name)
        except FileExistsError:
            pass
        if self.incremental:
            self.linked.add(name)

    def axes(self, case):
        provider = self.provider
        for cell in case['rounds']:
            for axis in 'XY':
                key = provider.group_key(cell), axis
                if key not in self.models:
                    digest = provider.digest(str(key))
                    if digest in self.proofs:
                        self.models[key] = self.proofs[digest][1]
        row = dict(M=len(case['rounds'])-1, prices=None)
        try:
            axes = prices.price_axes(self, self.root, case, self.models, nonpositive=self.nonpositive,
                                     matched_recovery=self.recovery)
        except ValueError as exc:
            row['preparation_hold'] = str(exc)
            # An already sampled probe is no longer a pending physical cell.
            # Advance the proposal cursor only. It cannot supply a missing price.
            if str(exc).startswith('Nonpositive H-chain price prediction'):
                for cell in case['rounds']:
                    if (self.worker.group_key(cell), cell['R_outer']) in self.observed:
                        continue
                    try:
                        prices.price_axes(self, self.root, dict(case, rounds=[cell]), self.models,
                                          nonpositive=self.nonpositive, matched_recovery=self.recovery)
                    except ValueError:
                        break
        else:
            row.update(price_axes=axes, prices=[a['unit_price_RZ'] for a in axes])
        self.rows[case['id']] = row
        return row

    def __getattr__(self, key):
        return getattr(self.provider, key)

    def sha(self, path):
        # Evidence for a new registration points to the canonical model
        # copied into the new RUN, never to a guessed digest of the old file.
        original, model = self.proofs[path.stem]
        if path not in self.hashes:
            self.hashes[path] = hashlib.sha256(json.dumps(model, sort_keys=True,
                separators=(',', ':')).encode()).hexdigest()
        return self.hashes[path]

    def audit_horizons(self, plan, groups):
        # price_dependencies visits only cells of this design's physical
        # group. Preserve the DIRECT identity test and the shared minimum M.
        design, = plan['designs']
        key = self.worker.design_key(design)
        cases = groups[key]
        signature = (tuple(c['id'] for c in cases), design['mode'],
                     tuple(c['id'] for c in design['anchors']),
                     (design.get('holdout') or {}).get('id'))
        previous = self.horizons.get(key)
        if not previous or previous[0] != signature:
            value = rnd.preparation_horizons(dict(plan, cases=cases), self.worker)
            self.horizons[key] = signature, value
        return self.horizons[key][1]

    def calibrate(self, selected, seen, ranks, pending_prices, hold):
        from .rpe_hchain_adaptive_price import designs, progress
        # Only new physical groups need the original base calibration. All
        # registered groups and inherited models stay in memory.
        missing = [c for c in selected if c['id'] not in self.state['prices'] and
                   any((self.worker.group_key(cell),axis) not in self.models
                       for cell in c['rounds'] for axis in 'XY')]
        if not missing:
            return
        plan = dict(self.plan, cases=missing, designs=designs(missing, self.worker))
        groups = defaultdict(list)
        if self.incremental:
            for case in missing:
                cid = case['id']
                if cid not in self.price_groups:
                    self.price_groups[cid] = {self.worker.group_key(c) for c in case['rounds']}
                for key in self.price_groups[cid]:
                    groups[key].append(case)
        for design in plan['designs']:
            try:
                if self.stage1 and any(c['id'] in self.stage1.passed for c in groups[self.worker.design_key(design)]):
                    self.stage1.pass_cells.update(c['id'] for c in design['anchors'] + design['adaptive_holdouts'])
                if all((self.worker.design_key(design),a) in self.models for a in 'XY'):
                    continue
                for cell in [*design['anchors'], *design['adaptive_holdouts']]:
                    for i in range(self.provider.path_count(plan,cell)):
                        if (cell['id'],i) in self.paid:
                            self.link_price(cell, i)
                subplan = progress(self.provider, dict(plan, designs=[design]), self.root,
                                   cache=self.calibration, wait_for_calibration=True)
                active, = subplan['designs']
                if active['adaptive_status'] in ('DIRECT', 'VALIDATED'):
                    fitted, _ = prices.fit_models(self.provider, subplan, self.root, require_holdout=True)
                    if fitted and all(m['direct'] for m in fitted.values()):
                        records = {}
                        for key,model in fitted.items():
                            digest = self.provider.digest(str(key))
                            path = str(self.root/'price_models'/(digest+'.json'))
                            records[path] = model
                            self.proofs[digest] = path, model
                        self.planner.record(models=records)
                        self.models.update(fitted)
                        continue
                self.dependencies = [self.outputs[f"prices/{cell['id']}-{i}.json"]['key']
                                     for cell in active['anchors']
                                     for i in range(self.provider.path_count(plan,cell))
                                     if (cell['id'],i) in self.paid]
                rnd.adaptive_price_audits(self, subplan, self.root, self.provider, self.settings,
                    self.budgets, seen, set(), {}, dynamic_ranks=ranks, worker=self.worker,
                    pending_prices=pending_prices,
                    horizons=self.audit_horizons(subplan, groups) if self.incremental else None)
            except Exception as exc:
                hold(design, exc)
        for c in missing:
            try:
                self.axes(c)
                self.planner.issues.pop(('calibration', c['id']), None)
            except Exception as exc:
                self.planner.issue('calibration', c['id'], exc)

    def progress_or_hold(self, provider, plan, run, design, **options):
        try:
            if not self.incremental:
                result = self.price_progress(provider, plan, run, design, **options)
                self.planner.issues.pop(('price_progress', design['holdout']['id']), None)
                return result
            # Only a newly paid path can advance an outstanding matched look.
            # Keep its dependencies with the work, never cache a failed read.
            key = design['holdout']['id'], options['allow_extra']
            waiting = self.waiting_prices.get(key)
            if waiting:
                previous, result, work, deps = waiting
                if previous == design and not any((c['id'], i) in self.paid for _, c, i in work):
                    self.dependencies = deps
                    return result, work
                del self.waiting_prices[key]
            result, work = self.price_progress(provider, plan, run, design, **options)
            self.planner.issues.pop(('price_progress', key[0]), None)
            if work:
                self.waiting_prices[key] = design, result, work, self.dependencies
            return result, work
        except Exception as exc:
            self.planner.issue('price_progress', design['holdout']['id'], exc)
            # matched_price_wave treats ValueError as a per-probe HOLD without
            # caching a decision or suppressing a subsequent retry.
            raise ValueError(str(exc)) from exc

    def price_wave(self, results):
        eligible = rnd.exploratory_price_candidates(results,
            group=None if self.incremental else lambda r: comparison_group(self.cases[r['configuration_id']]),
            adaptive=self.state['problem']['search']['scaled_shots'].get('adaptive_bounds') is True)
        winners = {a['configuration_id'] for a in results['PR_DF']['scaled_shots']['estimated_order']}
        if self.stage1:
            eligible.difference_update(self.all_failed)
            winners.difference_update(self.all_failed)
            references = {cid for cid in eligible | winners if self.stage1.reference(self.cases[cid])}
            eligible.difference_update(references)
            winners.difference_update(references)
            self.stage1.prepare(eligible | winners)
        selected = [c for cid,c in self.cases.items() if cid in eligible or cid in winners]
        if self.samer:
            self.samer.update(c['id'] for c in selected if c['method'] == 'PR_DF')
            selected = [c for c in selected if c['method'] != 'PR_DF']
        held = set()
        pending_prices = {}
        for key in self.matched_pending:
            item = self.answers.pending.get(key)
            if item:
                request = item['request']
                spec = request['preparation']
                pending_prices[spec['stage'], spec['inputs']['PLAN.json'], spec['outputs'][0]] = request

        def hold(design, exc):
            cells = list(design.get('anchors', ())) + list(design.get('adaptive_holdouts', ()))
            if design.get('holdout'):
                cells.append(design['holdout'])
            held.update(c['id'] for c in cells)
            probe = (design.get('holdout') or (cells[0] if cells else {})).get('id', 'unknown')
            self.planner.issue('price_progress', probe, exc)

        usable = []
        for case in selected:
            cid = case['id']
            try:
                if cid not in self.rows:
                    if cid in self.state['prices']:
                        axes = next(iter(self.state['prices'][cid]['methods'].values()))['axes']
                        self.rows[cid] = dict(M=len(case['rounds'])-1, price_axes=[dict(a) for a in axes], prices=True)
                    else:
                        self.axes(case)
                usable.append(case)
                self.planner.issues.pop(('price', cid), None)
            except Exception as exc:
                held.update(c['id'] for c in case['rounds'])
                self.planner.issue('price', cid, exc)
        selected = usable
        eligible = {c['id'] for c in selected if c['id'] in eligible}
        ranks = {}
        plan = dict(self.plan, cases=selected, exploratory_price_cases=eligible)
        seen = self.seen.copy()
        try:
            self.calibrate(selected, seen, ranks, pending_prices, hold)
            self.planner.issues.pop(('calibration', 'designs'), None)
        except Exception as exc:
            self.planner.issue('calibration', 'designs', exc)
            held.update(Path(name).stem.rsplit('-', 1)[0] for _, _, name in pending_prices)

        def match(batch):
            return rnd.matched_price_wave(
                self, batch, self.fixed, self.root, self.provider, self.worker,
                self.settings, self.budgets, results, self.rows, seen, set(), {}, self.cache,
                dynamic_ranks=ranks, nonpositive=self.nonpositive, matched_recovery=self.recovery,
                price_progress=self.progress_or_hold, pending_prices=pending_prices, on_price_hold=hold)

        changed = False
        while True:
            before = len(self.observed), len(self.recovery)
            try:
                changed |= match(plan)
            except Exception:
                # Retain the shared fixed-cell map on the normal path. Only
                # isolate individual cases when constructing a campaign fails.
                for case in selected:
                    cid = case['id']
                    try:
                        changed |= match(dict(plan, cases=[case], exploratory_price_cases=eligible & {cid}))
                    except Exception as exc:
                        held.update(c['id'] for c in case['rounds'])
                        self.planner.issue('price', cid, exc)
            if before == (len(self.observed), len(self.recovery)):
                break
            for cid in eligible:
                try:
                    self.axes(self.cases[cid])
                except Exception as exc:
                    self.planner.issue('price', cid, exc)
        if self.stage1 and held:
            self.stage1.classified = False
        for key, rank in ranks.items():
            if key in self.answers.pending:
                item = self.answers.pending[key]
                item['priority'] = list(rank)
                if self.stage1:
                    self.stage1.rank(key, item)
                item['price_units'] = rank[3] if rank[1] == 2 else rank[2]
                if rank[1] == 2:
                    item['seconds'] = max(60, 15 + rank[3] * self.planner.ops.get('price_seconds_per_unit', .05))
        # A HOLD has no new rank. Preserve the preceding requests of just
        # that design, while reconciling the successful part of the wave.
        retained = set(ranks)
        for key in self.matched_pending - ranks.keys():
            item = self.answers.pending.get(key)
            if item and held and any(Path(name).stem.rsplit('-', 1)[0] in held
                                     for name in item['request']['preparation']['outputs']):
                retained.add(key)
            else:
                self.answers.pending.pop(key, None)
        if self.stage1 and self.stage1.retiring:
            self.stage1.stopped += sum(name not in self.stage1.ordinary and
                name[7:].rsplit('-',1)[0] not in held for name in self.stage1.retiring)
            self.stage1.status['stopped'] = self.stage1.stopped
            if self.planner.run.get('monitor_version'):
                from .rpe_minimal_monitor import physical_group
                for name in self.stage1.retiring - self.stage1.ordinary.keys():
                    pid = name[7:].rsplit('-',1)[0]
                    if pid not in held and pid in self.stage1.memory.cells:
                        self.stage1.withdrawn[physical_group(self.stage1.memory.cells[pid])] += 1
        self.matched_pending = retained
        if changed:
            for case in selected:
                try:
                    if case['id'] in eligible:
                        self.axes(case)
                except Exception as exc:
                    self.planner.issue('price', case['id'], exc)
        self.eligible = eligible
        for case in selected:
            cid = case['id']
            try:
                axes = self.rows[cid].get('price_axes')
                if not axes:
                    continue
                registered = self.state['prices'].get(cid)
                if registered and next(iter(registered['methods'].values()))['axes'] == axes:
                    continue
                self.register(case, axes)
            except Exception as exc:
                self.planner.issue('price', cid, exc)

    def advance(self, changed):
        start = time.monotonic()
        updates = [self.answers.rows[k] for kind,k in changed
                   if kind.startswith('PREPARATION:') and k in self.answers.rows]
        if self.stage1 and self.closing:
            if any(not kind.startswith('PREPARATION:') and cid not in self.cases for kind,cid in changed):
                self.stage1.retry = True
            changed = {(kind,cid) for kind,cid in changed if kind.startswith('PREPARATION:') or cid in self.cases}
        if self.started:
            self.index(updates)
        else:
            updates = [r for r in updates if 'ended' in r]
        if self.leader_prices:
            try:
                self.leader_prices.collect(updates)
            except (KeyError,TypeError,OSError,ValueError) as exc:
                self.planner.issue('leader_collect','retry',exc)
        if 'decision_ids' not in vars(self):
            self.decision_ids = {r['request_id'] for name in ('decisions', 'intermediate')
                                 for r in self.state.get(name, ())}
        decisions = self.decision_ids
        intermediate = []
        additions, direct = [], []
        for row in updates:
            if self.closing:
                try:
                    self.closing.collect(row)
                except Exception as exc:
                    self.closing.errors[row['key']] = str(exc)[:160]
            if row.get('diagnostic'):
                continue
            if row.get('screen'):
                try:
                    decision = read(Path(row['directory'])/'artifacts/DECISION_RESULT.json')
                    if decision['request_id'] not in decisions:
                        if row.get('precision') or 'precision' in decision:
                            if not self.precision or row.get('precision') != decision['precision']['job']:
                                raise ValueError('Different precision source')
                            from .rpe_minimal_precision import FIRST
                            if (decision['precision']['frontier'] == FIRST and decision['status'] == 'INCONCLUSIVE'):
                                decision['certificate'] = str(Path(row['directory'])/'artifacts/MSE_PROOF.json.gz')
                                self.precision.accept(decision)
                                intermediate.append(decision)
                                continue
                            self.precision.accept(decision)
                        if 'receipts' in decision:
                            direct.extend(self.revise_prices(row, decision))
                        additions.append(decision)
                    self.planner.issues.pop(('decision_result', (row['kind'], row['key'])), None)
                except Exception as exc:
                    if self.precision and row.get('precision'):
                        self.precision.holds[row['precision']] = str(exc)
                    self.planner.issue('decision_result', (row['kind'],row['key']), exc)
            elif self.precision and row.get('precision'):
                if self.precision.retry_of(row['precision']) != row['key']:
                    self.precision.holds[row['precision']] = 'Failed precision task'
        if self.precision:
            self.precision.seconds = time.monotonic()-start
            if any(row.get('precision') for row in updates):
                self.check_slots = None
        if self.precision or self.leader_prices:
            if self.answers.dirty:
                changed = changed | self.answers.dirty
                self.search.refresh(self.planner)
                self.answers.dirty = set()
        if intermediate:
            self.planner.record(new_intermediate=intermediate)
            decisions.update(d['request_id'] for d in intermediate)
        if additions:
            self.planner.record(new_decisions=additions, new_direct=direct)
            decisions.update(d['request_id'] for d in additions)
        affected = set()
        if self.terminal_allfail is not None:
            try:
                affected = self.terminal_allfail.update(changed, additions)
                self.all_failed = self.terminal_allfail.failed
                self.planner.issues.pop(('terminal_projection', 'retry'), None)
            except Exception as exc:
                # Projection is optional. Retry from accepted rows on the next wave.
                self.terminal_allfail.initial = True
                affected = set(self.all_failed)
                self.terminal_allfail.failed.clear()
                self.all_failed = frozenset()
                self.planner.issue('terminal_projection', 'retry', exc)
            if affected:
                self.samer.reprice = True
        if self.closing:
            self.closing.dirty.update(affected)
            self.closing.dirty.update(d['source']['configuration_id'] for d in additions if 'terminal_version' in d)
        if self.precision:
            begin = time.monotonic()
            try:
                self.precision.refresh(changed, additions)
                self.precision.available = True
            except Exception as exc:
                self.precision.available = False
                self.precision.initial = True
                self.planner.issue('precision_heads','retry',exc)
            self.precision.seconds += time.monotonic()-begin
        if self.stage1:
            try:
                self.stage1.map_prices(changed)
                self.planner.issues.pop(('price_memory', 'mapper'), None)
            except Exception as exc:
                self.planner.issue('price_memory', 'mapper', exc)
            self.stage1.observe(updates)
            if self.closing and (self.closing.neighbors.received() or any(
                    r.get('diagnostic') or r.get('contender') for r in updates)):
                self.stage1.retry = True
        revised = self.stage1.refresh(changed) if self.stage1 else set()
        scientific = not self.started or any(not kind.startswith('PREPARATION:') for kind,k in changed)
        refined_only = (self.precision and self.samer and self.started and not self.rebuild and updates
                        and all(r.get('precision') for r in updates)
                        and all(kind.startswith('PREPARATION:') or cid in {
                            d['precision']['source']['configuration_id'] for d in additions} for kind,cid in changed))
        if refined_only:
            winners = {d['precision']['source']['configuration_id'] for d in additions
                       if d['status'] == rnd.optimizer.PASS and d['precision']['source']['configuration_id']
                       in self.samer.active}
            try:
                begin = time.monotonic()
                self.samer.promote(winners)
                self.precision.seconds += time.monotonic()-begin
            except (ArithmeticError,ValueError,KeyError,TypeError,OSError):
                refined_only = False
        terminal_only = (not scientific and not self.rebuild and additions and self.samer
                and all('terminal_version' in d for d in additions)
                and all(r['kind'] == 'PREPARATION:determination' for r in updates))
        if terminal_only and not affected:
            self.determinations(self.last_results['PR_DF']['by_configuration'])
            self.planner.screen_status['requests'] = dict(Counter(a['kind'] for _, a in self.actions))
            return
        if not scientific and not revised and not additions and not affected and all(r['kind'] in ('PREPARATION:compile','PREPARATION:audit')
                                                   for r in updates):
            self.price_wave(self.last_results)
            if self.samer and self.samer.reprice and not self.answers.dirty:
                # An incomplete configuration can gain one usable interval
                # without advancing the Q3 frontier. Keep its snapshot private.
                from .rpe_minimal_screen import build_screen
                current = {(r['physical_id'], r['axis']): r for r in self.state['direct']}
                try:
                    snapshot = build_screen(self.planner.run, self.plan, self.adaptive.search_cases,
                                            self.last_results['PR_DF']['by_configuration'],
                                            {**current, **self.samer.current})
                except (OSError, KeyError, ValueError, TypeError, ArithmeticError):
                    snapshot = None
                if snapshot and self.leader_prices:
                    snapshot.dual_prices(self.leader_prices.ceilings)
                self.samer.reconsider(snapshot)
            return
        from .rpe_df_closure_screening import recorded_closure
        if 'closure_by_cell' not in vars(self):
            self.closure_by_cell = {}
            self.closure_offset = 0
        records = self.state['decisions']
        closure = self.closure_by_cell
        for check in records[self.closure_offset:]:
            for item in check.get('rounds', {}).values():
                closure[item['physical_id']] = recorded_closure(item)
        self.closure_offset = len(records)
        rows = []
        for cid, row in self.search.allocations.items():
            evidence = dict(self.state.get('entries', {}).get(cid, {}).get('signal_closure', {}))
            if any(a['status'] == rnd.optimizer.PASS for a in row.get('allocations', ())):
                evidence.update((str(i),closure[c['id']]) for i,c in enumerate(self.cases[cid]['rounds'])
                                if c['id'] in closure)
            rows.append(dict(row, signal_closure=evidence) if evidence else row)
        current = {(item['physical_id'],item['axis']):item for item in self.state['direct']}
        indexed = self.indexed
        projected = rows if self.incremental else kappa_rows(
            self.plan, indexed, rows, current, self.excluded, all_failed=self.all_failed)
        if self.state.get('policy') is not None and not terminal_only:
            self.groups = decide_price_groups({k:c for k,c in indexed.items() if c['method']=='PR_DF'}, rows, current,
                                              cohort=comparison_group)
        leaders = {}
        for (method,cid), best in self.search.results.items():
            if best and method == 'PR_DF':
                if self.incremental:
                    key = best['M']
                    if key not in leaders or best['cost'] < leaders[key]['cost']:
                        leaders[key] = dict(best, leads_horizon=True)
                    continue
                key = comparison_group(indexed[cid])
                if key not in leaders or (best['cost'], best['M'], cid) < (
                        leaders[key]['cost'], leaders[key]['M'], leaders[key]['configuration_id']):
                    leaders[key] = dict(best, leads_group=key)
        results = dict(PR_DF=dict(by_configuration=rows, stop_reason=None,
                                  scaled_shots=dict(estimated_order=list(leaders.values()))))
        self.last_results = results
        if (scientific and not refined_only) or (self.samer and direct):
            self.price_wave(results)
            if self.samer and self.answers.dirty:
                # Select again with the new points before advancing any family.
                return
        from .rpe_minimal_screen import build_screen, report
        boundary = dict(PR_DF=dict(by_configuration=projected))
        options = {}
        updated_ids = affected if terminal_only else None
        if refined_only:
            updated_ids = affected | {cid for method,cid in changed if not method.startswith('PREPARATION:')}
        if self.incremental and self.started and not self.rebuild and not additions:
            updated_ids = {cid for method, cid in changed if not method.startswith('PREPARATION:')}
        if self.stage1:
            if revised and updated_ids is not None:
                updated_ids.update(revised)
            projected = self.stage1.project(rows)
            boundary = dict(PR_DF=dict(by_configuration=projected))
            current = self.stage1.intervals
        if self.planner.run.get('kappa_price_screen', {}).get('layers'):
            # Rebuild only at an actual frontier, after a price change or a new leader.
            if self.incremental:
                # No intervals means no price-based deferrals. Refresh ordinary
                # series in __call__, plus competitors of revised PR_DF leaders.
                affected = {g for g in leaders.keys() | self.previous_leaders.keys()
                            if leaders.get(g) != self.previous_leaders.get(g)}
                if affected and updated_ids is not None:
                    competitors = {cid for cid, case in indexed.items()
                                   if case['method'] == 'PR_DF' and case['M'] in affected}
                    updated_ids.update(competitors)
                    self.search.refresh_routes(self.planner, competitors)
                self.previous_leaders = leaders
            if self.rebuild or (additions and not terminal_only) or (not self.incremental and any(
                    method == 'PR_DF' and ((method, cid) not in self.search.ready or
                        any(a['status'] == rnd.optimizer.PASS for a in
                            self.search.allocations.get(cid, {}).get('allocations', ())))
                    for method, cid in changed)):
                self.search.price_screen = build_screen(self.planner.run, self.plan, self.adaptive.search_cases,
                                                        projected if self.stage1 else rows, {**current, **self.samer.current}
                                                        if self.samer else current)
                if self.stage1:
                    self.stage1.bind(self.search.price_screen)
                if self.leader_prices:
                    self.search.price_screen.dual_prices(self.leader_prices.ceilings)
                self.rebuild = False
                if self.state.get('routes'):
                    ids = None
                    if self.stage1 and self.started:
                        active = {cid for _,cid in self.search.ready} | self.search.screened.keys()
                        ids = {cid for cid in active if comparison_group(indexed[cid]) in self.stage1.updated}
                    if self.stage1:
                        self.stage1.updated.clear()
                    if refined_only:
                        groups = {comparison_group(indexed[cid]) for cid in updated_ids}
                        ids = {cid for cid,c in indexed.items() if comparison_group(c) in groups}
                    self.search.refresh_routes(self.planner,ids)
            if self.samer:
                self.samer.reconsider(self.search.price_screen)
            options['price_screen'] = self.search.price_screen
            # Only this frontier sees the new, reversible allocation estimates.
            # Neither the index nor the next screen is built from that projection.
            if self.search.screened:
                boundary = dict(PR_DF=dict(by_configuration=[
                    r if r['configuration_id'] in self.all_failed else self.search.screened.get(r['configuration_id'], r)
                    for r in projected]))
        added = self.adaptive.advance(boundary, updated_ids=updated_ids, **options)
        if options:
            screen = self.search.price_screen
            temporary = screen.exploratory_results(boundary)['PR_DF']['by_configuration']
            self.planner.screen_status, self.finalists = report(screen, self.adaptive, temporary,
                                                                 self.search.deferred)
            self.rebuild = bool(added)
        self.cases.update((c['id'],c) for c in added)
        if self.stage1:
            self.stage1.monitor_dirty.update(c['id'] for c in added)
        self.indexed.update((c['id'],dict(c,M=len(c['rounds'])-1)) for c in added)
        signals = {name for r in updates if r['kind'] == 'PREPARATION:signal' for name in r.get('outputs', ())}
        if not self.started or added or signals:
            self.signal_wave(signals)
        if self.state.get('policy') is not None and (scientific or additions or affected):
            self.determinations(rows)
        if options and self.planner.run.get('molecule') == 'H4':
            self.planner.screen_status['families'] = dict(Counter(
                v[0] for v in getattr(self.adaptive, 'family_progress', {}).values()))
            self.planner.screen_status['requests'] = dict(Counter(a['kind'] for _, a in self.actions))
        self.started = True

    def unstarted_seeds(self):
        # The ordinary import retains floors only for series with accepted Q3.
        # A ready seed without a first Q3 will never see a new signal event.
        source = self.planner.run.get('seed_floor_snapshot')
        if self.started or not source:
            return
        from .rpe_scaled_shots import fixed_grid_start
        snapshot = read(Path(source))
        if snapshot['adaptive']['fixed_plan_sha256'] != self.adaptive.fixed_sha:
            raise ValueError('Seed floors belong to another fixed PLAN')
        floors = snapshot['terminal_minima']
        del snapshot
        policy = self.state['problem']['search']['scaled_shots']
        for case in self.adaptive.seed:
            cid = case['id']
            if cid in self.state['terminal_minima'] or cid in self.adaptive.aliases:
                continue
            candidate = dict(M=len(case['rounds'])-1, terminal_shot_minimum=floors.get(cid, 1))
            if policy.get('compare_paper') or fixed_grid_start(candidate, policy)[0] != float('inf'):
                yield case
            elif self.stage1 and self.planner.run.get('monitor_version'):
                self.stage1.floor_excluded.add(cid)

    def signal_wave(self, signals=()):
        from .rpe_minimal_wave import prepare
        pending = [c for c in self.adaptive.seed if c['id'] not in self.adaptive.aliases
                   and not (self.stage1 and self.stage1.reference(c))
                   and any(f"signals/{cell['id']}.json" not in self.outputs for cell in c['rounds'])]
        self.dependencies = ()
        if self.stage1 and self.planner.run.get('monitor_version'):
            for c in pending:
                for cell in c['rounds']:
                    if f"signals/{cell['id']}.json" not in self.outputs:
                        self.stage1.consumers[cell['id']].add(c['id'])
        if pending:
            plan = dict(self.plan, cases=pending, designs=[])
            batches = rnd.batches(plan, self.root, self.worker, self.settings['batch_sizes'],
                                  dict(signal=True), common_priority=True, finish_small=True,
                                  outputs=self.outputs)
            for batch in batches:
                prepare(self.planner, plan, [((0, 1), batch, ())], cache=self.artifact_cache,
                        adapter_root=self.adapters.get("signal"))
        ranks = {}
        adaptive = self.adaptive
        if self.stage1:
            from copy import copy
            adaptive = copy(adaptive)
            adaptive.waves = [[c for c in wave if not self.stage1.reference(c)] for wave in adaptive.waves]
        rnd.submit_adaptive_signals(self, self.plan, adaptive, self.root, self.worker, self.settings,
                                    self.budgets, set(), set(), {}, dynamic_ranks=ranks, outputs=self.outputs)
        for key, rank in ranks.items():
            if key in self.answers.pending:
                # Only adaptive signals unlock a new κ route. Keep their internal
                # order and the seed and price bands unchanged.
                self.answers.pending[key]['priority'] = list(rank) if self.incremental else [0, *rank]
        from itertools import chain
        seed = (c for c in self.adaptive.seed if signals and any(
                f"signals/{cell['id']}.json" in signals for cell in c['rounds']))
        for case in chain(seed, self.unstarted_seeds(), *adaptive.waves):
            if self.stage1 and self.stage1.reference(case):
                continue
            cid = case['id']
            if (cid in self.adaptive.aliases or cid in self.adaptive.retired_ids
                    or cid in self.state.get('routes', {}) or cid in self.state['terminal_minima']):
                continue
            names = [f"signals/{cell['id']}.json" for cell in case['rounds']]
            if self.stage1 and self.planner.run.get('monitor_version'):
                self.stage1.monitor_dirty.add(cid)
                for name in names:
                    if name not in self.outputs:
                        self.stage1.consumers[name[8:-5]].add(cid)
            if all(name in self.outputs for name in names):
                self.route(case, names)

    def inherit_route(self, row):
        from .rpe_preparation_artifacts import hchain_q3_hashes
        template = read(Path(row['directory'])/'REQUEST.json')
        for key in ('request_id','N_X','N_Y','origin','hchain_input_cache'):
            template.pop(key, None)
        # Workers already stage from this CAS. Only a separate input root
        # or local phase-2 packet construction needs another published copy.
        source = self.planner.run['inherited_inputs']
        if source != self.planner.run.get('inputs') or self.state.get('policy') is not None:
            for sha in hchain_q3_hashes(template).values():
                path = Path(source)/sha[:2]/sha
                self.artifact_cache.put({sha:base64.b64encode(path.read_bytes()).decode()})
            self.artifact_cache.publish()
        self.planner.record(routes={row['configuration_id']:template})

    def route_inputs(self, case, names):
        import rpe_hchain_q3 as q3
        from .rpe_preparation_artifacts import reference_hchain_q3
        for name in names:
            self.link(name)
        cid = case['id']
        entry, route = q3.prepared_signals(self.provider, self.root, self.plan, case,
                                            interpreter=self.planner.run['python'])
        template = dict(method=case['method'], configuration_id=cid, route=route,
            expected=dict(configuration_id=cid, M=len(case['rounds'])-1, signal_source=entry['signal_packet']),
            hchain_proof_storage=self.planner.run['hchain_proof_storage'],
            execution_profile=dict(self.state['round']['executor'], dp_workers=None))
        request = reference_hchain_q3(template, self.artifact_cache)
        self.artifact_cache.publish()
        return request, entry

    def route(self, case, names):
        cid = case['id']
        request, entry = self.route_inputs(case,names)
        self.planner.record(routes={cid:request}, entries={cid:entry},
            terminal_minima={cid:entry.get('terminal_shot_minimum', 1)},
            dependencies={cid:list(dict.fromkeys(self.outputs[name]['key'] for name in names))})

    def register(self, case, axes):
        from rpe_hchain_q3 import METHOD_LABELS
        cid = case['id']
        entry = self.state.get('entries', {}).get(cid)
        if not entry:
            series = self.search.series[case['method'],cid]
            row = next(iter(series.values()))
            request = read(Path(row['directory'])/'REQUEST.json')
            bundle = request['route']['configurations'][cid]
            entry = dict(configuration_id=cid, configuration=str(Path(
                             request['expected']['signal_source']).with_name('CONFIGURATION.json')),
                         configuration_sha256=bundle['configuration']['sha256'],
                         signal_packet_sha256=bundle['signal_packet']['sha256'])
        for axis in axes:
            evidence = axis['price_evidence']
            if isinstance(evidence, dict) and evidence.get('path'):
                path = Path(evidence['path'])
                if path.parent == self.root/'price_models':
                    path.parent.mkdir(exist_ok=True)
                    data = self.proofs[path.stem][1]
                    tmp = path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(data, sort_keys=True, separators=(',', ':')))
                    tmp.replace(path)
        record = {}
        from types import SimpleNamespace
        prices.register_prices(SimpleNamespace(retain=lambda path, data:record.update(data)),
                               self.plan, METHOD_LABELS[case['method']], entry, axes)
        self.planner.record(prices={cid:record})
        # Local price registrations already mark their series dirty. There
        # are no interval estimates to revoke on the phase-1 runs.
        if not self.incremental:
            self.rebuild = True

    def revise_prices(self, row, decision):
        from types import SimpleNamespace
        from rpe_hchain_auto_screen import ScreenBackend
        from .rpe_price_policy import PricePolicy
        # Each packet is bound to just one physical cell. Use the existing P4
        # aggregation with accepted paths, with events kept in the result tree.
        request = read(Path(row['directory'])/'REQUEST.json')
        sha = request['preparation']['inputs']['PHASE2_PACKET.json']
        packet = read(self.artifact_cache.root/sha)
        action = packet['action']
        cell = next(c for c in packet['case']['rounds'] if c['id'] == action['physical_id'])
        for i in range(self.plan['scope']['price_paths']):
            if (cell['id'], i) in self.paid:
                self.link_price(cell, i)
        backend = ScreenBackend.__new__(ScreenBackend)
        backend.plan, backend.run = self.plan, self.root
        backend.wave = SimpleNamespace(directory=self.root/'results/inputs')
        backend.revisions = SimpleNamespace(policy=PricePolicy(revision_mode='APPLY'))
        records = backend.price_records(action, decision, cell)
        decision.pop('receipts')
        return records

    def upper(self, key):
        from .rpe_minimal_store import interval
        from .rpe_method_optimizer import frac
        if key not in self.terminal_bounds:
            self.terminal_bounds[key] = frac(interval(self.answers.rows[key])[1])
        return self.terminal_bounds[key]

    def determinations(self, rows):
        from .rpe_minimal_wave import price_cohorts, screen
        allowed = None
        if self.planner.run.get('molecule') == 'H4':
            progress = getattr(self.adaptive, 'family_progress', {})
            allowed = price_cohorts(self.cases, rows, self.state,
                                    ((pr_group(*key[:2]), progress.get(key, ('OPEN',))[0])
                                     for key in self.adaptive.families), all_failed=self.all_failed)

        options = dict(refined=self.precision.refined) if self.precision else {}
        if self.leader_prices and self.leader_prices.ceilings:
            options['ceilings'] = self.leader_prices.ceilings
        self.actions, result, _ = screen(self.cases, rows, self.state, self.plan['scope']['price_paths'],
                                         self.upper, allowed, **options)
        finalists = {g:v for g,v in self.finalists.items() if allowed is None or g in allowed}
        if self.leader_prices:
            finalists = {g:v for g,v in finalists.items()
                         if self.leader_prices.status.get(g,{}).get('group_close_ready',True)}
        if finalists:
            from .rpe_phase1_screening import check_action
            from .rpe_phase2_decision import allocation_id
            self.actions = [(group, a) for group, a in self.actions
                            if group not in finalists or a['kind'] != 'PRICE']
            for group, winner in finalists.items():
                for pid in sorted({pid for pid,_ in winner['required_p4']}):
                    action = check_action(dict(winner, allocation=allocation_id(winner)), 'PRICE',
                                          stage='P4', physical_id=pid)
                    self.actions.append((group, action))
        self.actions = [(result['details'].get(action.get('allocation'), {}).get('job'), action)
                        for _, action in self.actions]
        if allowed is None:
            self.fill_checks()
        else:
            # Dispatch has the worker heartbeats and sized ready tasks.
            self.check_slots = None

    def fill_checks(self, *, cpu_wait=None, beats=None):
        from .rpe_phase2_decision import capacity
        if 'screen_files' not in self.planner.run:
            return
        slots = capacity(sum(n['cpu'] for n in self.planner.ops['nodes'].values()),
                         bool(self.matched_pending) if cpu_wait is None else cpu_wait, self.state['policy'])
        self.check_slots = slots
        self.cpu_wait = cpu_wait
        # A new P4 burst may move an unchanged terminal check below the slot
        # limit. Keep its assignment while the same inconclusive Q3 needs it.
        terminals = {source for source, a in self.actions if a.get('kind') == 'TERMINAL'}
        offered = set()
        if beats is not None:
            # After a version change assigned work is in the inbox but pending
            # starts empty. Keep running checks (including gated PRICE) until intake.
            for key, (node, task) in self.planner.assigned.items():
                if task['kind'] != 'PREPARATION:determination' or key in self.answers.rows:
                    continue
                hb = beats.get(node)
                if not hb or key not in hb['queued']:
                    self.answers.pending.setdefault(key, task.copy())
                    offered.add(key)
        retained = (key for key in self.checks if key in self.planner.assigned
                    and key in self.answers.pending
                    and terminals.intersection(self.answers.pending[key]['dependencies']))
        for key in sorted(retained, key=lambda k:self.answers.pending[k].get('priority', ())):
            if len(offered) >= slots:
                break
            offered.add(key)
        exhausted = set()
        if self.precision and self.precision.available:
            begin = time.monotonic()
            try:
                self.precision.offer(slots, offered)
                self.planner.issues.pop(('precision_queue','retry'),None)
            except Exception as exc:
                self.planner.issue('precision_queue','retry',exc)
            self.precision.seconds += time.monotonic()-begin
        for rank, (source, action) in enumerate(self.actions):
            if len(offered) >= slots:
                break
            try:
                if source is None:
                    raise KeyError(action['allocation'])
                key = self.decision(action, source, rank)
                self.planner.issues.pop(('decision', action.get('configuration_id', rank)), None)
                if key in self.answers.pending:
                    task = self.answers.pending[key]
                    ready = all(dep in self.answers.rows and
                                self.answers.rows[dep]['outcome_status'] != 'PREPARATION_FAILED'
                                for dep in task['dependencies'])
                    if key in self.planner.assigned or (ready and not self.planner.exhausted(key)):
                        offered.add(key)
                    elif self.planner.exhausted(key):
                        exhausted.add(key)
                    else:
                        self.answers.pending.pop(key, None)
            except Exception as exc:
                self.planner.issue('decision', action.get('configuration_id', rank), exc)
        for key in set(self.checks) - offered - exhausted:
            if self.answers.pending.get(key,{}).get('diagnostic'):
                continue
            self.answers.pending.pop(key, None)
        self.checks = offered

    def decision(self, action, source, rank, *, diagnostic_bounds=None):
        from rpe_hchain_phase2_backend import decision_packet
        if self.stage1 and action['kind'] == 'MSE':
            row = self.answers.rows[source]
            run = self.planner.run
            plan = {k:self.plan[k] for k in ('binding','compiler','owner','target','provider_contract')}
            case = self.cases.get(row['configuration_id'])
            if case is None and action.get('diagnostic'):
                case = self.closing.neighbors.extra[row['configuration_id']]
            packet = dict(plan=plan, case=case, action=action,
                          original=row['directory'], inputs=run['inputs'] if 'ended' in row else run['inherited_inputs'])
            if action.get('diagnostic'):
                packet['run'] = str(self.root)
            elif failed := self.precision.retry_of(source):
                # Distinguish the preparation packet without changing the
                # V2 binding, allocation, Q3 source or decision identity.
                packet['retry_of'] = failed
            return self.dispatch_check(packet, source, rank)
        row = self.answers.rows[source]
        directory = Path(row['directory'])
        request = read(directory/'REQUEST.json')
        cid = action['configuration_id']
        if action['kind'] == 'MSE':
            from .rpe_minimal_import import scientific_key
            if scientific_key(request) != source:
                raise ValueError('Different accepted Q3 request')
        route = request['route']
        if route.pop('input_storage', None):
            for item in route['configurations'][cid].values():
                sha = item['sha256']
                if 'ended' in row:
                    path = self.artifact_cache.root/sha
                else:
                    path = Path(self.planner.run['inherited_inputs'])/sha[:2]/sha
                item['json'] = path.read_text()
        # Use the accepted identity as input to the new check, not the transport envelope.
        identity = row.get('identity')
        if identity is None:
            with (directory/'OUTCOME.json').open('rb') as f:
                identity = json.load(f, parse_int=str)['identity']
            identity['M'] = int(identity['M'])
            identity['allocation'] = [{k:int(v) for k,v in a.items()} for a in identity['allocation']]
        request = {k:request[k] for k in ('configuration_id','method','route','N_X','N_Y','expected','cost')}
        request['request_id'] = source
        request['expected'].pop('signal_source', None)
        route.pop('interpreter', None)
        prior = dict(request_id=source, identity=identity, status=row['outcome_status'])
        if action['kind'] == 'TERMINAL':
            prior['MSE_upper'] = terminal_upper(row)
        if action['kind'] == 'MSE':
            from .rpe_minimal_store import interval
            from .rpe_method_optimizer import frac
            prior['MSE_lower'], prior['MSE_upper'] = [
                dict(numerator=hex(x.numerator), denominator=hex(x.denominator))
                for x in (map(frac,diagnostic_bounds) if diagnostic_bounds else (frac(interval(row)[0]),self.upper(source)))]
        packet = decision_packet(self.state['plan'], self.cases[cid], action, request, prior, [])
        if action['kind'] == 'PRICE':
            packet['indices'] = [i for i in range(self.plan['scope']['price_paths'])
                                 if (action['physical_id'], i) not in self.paid]
        return self.dispatch_check(packet, source, rank)

    def dispatch_check(self, packet, source, rank):
        from types import SimpleNamespace
        from rpe_hchain_auto_screen import ScreenBackend
        from .rpe_phase2_decision import digest
        action = packet['action']
        backend = ScreenBackend.__new__(ScreenBackend)
        backend.settings = self.settings
        backend.wave = SimpleNamespace(policy_id=digest(self.state.get('policy')))
        backend.screen_files = self.planner.run['screen_files']
        if action['kind'] == 'MSE':
            config = self.precision.config
            adapter = config['adapter']
            if action.get('diagnostic'):
                from .rpe_hchain_diagnostic import diagnostic_resources
                # An inherited packet must keep the adapter that defines its key.
                assigned = next((job for _, job in self.planner.assigned.values()
                                 if job.get('diagnostic') == source), None)
                if assigned:
                    adapter = assigned['precision_adapter']
                    workers, memory = assigned['cpu'], assigned['memory']
                else:
                    workers, memory = diagnostic_resources(packet['case'])
                    adapter = dict(config['diagnostic_adapter'], task_cpu_count=workers)
            if not action.get('diagnostic'):
                from .rpe_minimal_precision import FIRST
                b = action['binding']
                if b['frontier'] == FIRST or 'previous' in b:
                    if 'staged_adapter' not in vars(self):
                        self.staged_adapter = staged_profile(self.root)
                    adapter = self.staged_adapter
            backend.screen_files = dict(backend.screen_files or {}, MSE=adapter['preparation_adapter_manifest']['files'])
        raw = backend.serialize(packet)
        sha = hashlib.sha256(raw).hexdigest()
        spec = backend.preparation(packet['plan'], action['kind'], sha)
        if action['kind'] == 'MSE':
            spec['preparation']['outputs'].append('MSE_PROOF.json.gz')
        self.artifact_cache.put({sha:base64.b64encode(raw).decode()})
        self.artifact_cache.publish()
        if action['kind'] == 'MSE':
            if action.get('diagnostic'):
                return self.answers.offer(spec, priority=(0,-.5), dependencies=[source],diagnostic=source,
                                          precision_adapter=adapter,cpu=workers,memory=memory,seconds=1800)
            return self.answers.offer(spec, priority=(2,rank), dependencies=[source],
                    precision_adapter=adapter, v2_frontier=b['frontier'], cpu=1, memory=config['memory'], seconds=config['seconds'])
        return self.answers.offer(spec, priority=(self.plan['scope']['M']+1, rank), dependencies=[source])
