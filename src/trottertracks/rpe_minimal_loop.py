"""Connect the scoped H-chain round to the in-memory accepted index."""
import base64
import hashlib
import json
import os
from pathlib import Path

import run_rpe_hchain_round as rnd

from . import rpe_hchain_matched_price as matched
from . import rpe_hchain_prices as prices
from .rpe_hchain_adaptive_scope import AdaptiveCases
from .rpe_hchain_determination import phase1_wave
from .rpe_hchain_price_wave import decide_price_groups
from .rpe_minimal_store import read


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
        for digest, text in self.data.items():
            tmp = self.root/(digest+'.tmp')
            tmp.write_bytes(base64.b64decode(text))
            os.replace(tmp, self.root/digest)
        self.data.clear()


class Cases(AdaptiveCases):
    def save(self):
        snapshot = self.planner.state['adaptive']
        self.planner.record(adaptive=dict(snapshot, waves=list(self.waves)),
                            new_cases=[c for wave in self.waves[len(snapshot['waves']):] for c in wave])


class Round:
    def __init__(self, planner, search):
        self.planner, self.search = planner, search
        self.state, self.answers = planner.state, planner.answers
        self.root = planner.root
        self.artifact_cache = Inputs(self.root)
        self.settings = self.state['round']['hchain']
        self.plan = dict(self.state['plan'], **{k:self.settings[k] for k in (
            'adaptive_price_calibration', 'matched_pr_price') if k in self.settings})
        self.provider, self.worker = rnd.load_provider(
            Path(planner.run['price_root'])/self.settings['provider_directory'], self.plan['provider_contract'])
        profiles = planner.run.get('preparation_profile', {}).get('preparation_profiles', ())
        self.adapters = {p['stage']:p['profile']['preparation_adapter_root'] for p in profiles}
        self.distributed = dict(finish_small_scaled_points=True, stage_adapter_roots=self.adapters)
        self.cases = {c['id']: c for c in self.state['cases']}
        saved = self.state['adaptive']
        seed = [self.cases[k] for k in saved['seed_ids']]
        self.adaptive = Cases(self.plan, seed, self.worker, planner.events, saved['fixed_plan_sha256'],
                              snapshot=saved)
        self.adaptive.planner = planner
        self.fixed = dict(self.plan, cases=seed)
        self.started = False
        self.matched_pending = set()
        self.checks = []
        self.actions = []
        self.indexed = {k:dict(c, M=len(c['rounds'])-1) for k,c in self.cases.items()}
        self.outputs, self.paid, self.seen = {}, set(), set()
        self.cache, self.recovery, self.nonpositive = {}, {}, {}
        self.models = prices.PriceModels({}, None)
        self.proofs = {Path(path).stem: (path, model) for path, model in self.state['models'].items()
                       if Path(path).parent.name == 'price_models'}
        self.hashes = {}
        for record in self.state.get('prices', {}).values():
            for method in record['methods'].values():
                for axis in method['axes']:
                    proof = axis['price_evidence']
                    if isinstance(proof, dict) and 'path' in proof:
                        self.hashes[proof['path']] = proof['sha256']
        for path, data in self.state['models'].items():
            if data.get('status') == 'VALIDATED' and data.get('prediction') in self.state['models']:
                self.cache[Path(path).parent.name] = dict(data, path=path, sha256=self.hashes.get(path),
                    models=self.state['models'][data['prediction']]['models'])
        self.rows = {}
        self.budgets = dict.fromkeys(self.settings['batch_sizes'], True)
        self.observed = set()
        self.dependencies = ()
        self.index(self.answers.rows.values())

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
        key = self.answers.offer(request, dependencies=self.dependencies)
        if key in self.answers.pending:
            self.artifact_cache.publish()
        else:
            self.artifact_cache.data.clear()
        return key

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
        if not any(self.outputs[f"prices/{cell['id']}-{i}.json"].get('ended')
                   for cell in [*design['anchors'], *design['adaptive_holdouts']]
                   for i in range(cap) if available(cell, i)):
            # The inherited snapshot already owns the calibrated cohort.
            if not validation:
                self.observed.add((self.worker.group_key(q9), design['matched_R']))
            return dict(status='WAITING_FOR_VALIDATION' if validation else 'INHERITED'), validation
        for cell in [*design['anchors'], *design['adaptive_holdouts']]:
            for i in range(cap):
                if available(cell, i):
                    self.link_price(cell, i)
        try:
            result, work = matched.progress(provider, plan, run, design, allow_extra=allow_extra)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            import logging
            logging.warning('Price input %s: %s', q9['id'], exc)
            raise
        if result.get('path'):
            path = result['path']
            decision = read(Path(path))
            forecast = decision['prediction']
            if path not in self.state['models']:
                self.planner.record(models={path:decision, forecast:read(Path(forecast))})
        return result, work

    def link_price(self, cell, index):
        name = f"prices/{cell['id']}-{index}.json"
        self.link(name)
        events = name[:-5]+'.events.json.xz'
        if events in self.outputs:
            self.link(events)

    def link(self, name):
        target = self.root/name
        target.parent.mkdir(exist_ok=True, parents=True)
        try:
            target.symlink_to(Path(self.outputs[name]['directory'])/'artifacts'/name)
        except FileExistsError:
            pass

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
        original, model = self.proofs[path.stem]
        if original not in self.hashes:
            self.hashes[original] = hashlib.sha256(json.dumps(model, sort_keys=True,
                separators=(',', ':')).encode()).hexdigest()
        return self.hashes[original]

    def price_wave(self, results):
        eligible = rnd.exploratory_price_candidates(results,
            adaptive=self.state['problem']['search']['scaled_shots'].get('adaptive_bounds') is True)
        winners = {a['configuration_id'] for a in results['PR_DF']['scaled_shots']['estimated_order']}
        selected = [c for cid,c in self.cases.items() if cid in eligible or cid in winners]
        for case in selected:
            cid = case['id']
            if cid not in self.rows:
                if cid in self.state['prices']:
                    axes = next(iter(self.state['prices'][cid]['methods'].values()))['axes']
                    self.rows[cid] = dict(M=len(case['rounds'])-1, price_axes=[dict(a) for a in axes], prices=True)
                else:
                    self.axes(case)
        ranks = {}
        plan = dict(self.plan, cases=selected, exploratory_price_cases=eligible)
        seen = self.seen.copy()
        changed = False
        while True:
            before = len(self.observed), len(self.recovery)
            changed |= rnd.matched_price_wave(self, plan, self.fixed, self.root, self.provider, self.worker,
                self.settings, self.budgets, results, self.rows, seen, set(), {}, self.cache,
                dynamic_ranks=ranks, nonpositive=self.nonpositive, matched_recovery=self.recovery,
                price_progress=self.price_progress)
            if before == (len(self.observed), len(self.recovery)):
                break
            for cid in eligible:
                self.axes(self.cases[cid])
        for key, rank in ranks.items():
            if key in self.answers.pending:
                item = self.answers.pending[key]
                item['priority'] = list(rank)
                if rank[1] == 2:
                    item['seconds'] = max(60, 15 + rank[3] * self.planner.ops.get('price_seconds_per_unit', .05))
        for key in self.matched_pending - ranks.keys():
            self.answers.pending.pop(key, None)
        self.matched_pending = set(ranks)
        if changed:
            for case in selected:
                if case['id'] in eligible:
                    self.axes(case)
        self.eligible = eligible
        for case in selected:
            cid = case['id']
            axes = self.rows[cid].get('price_axes')
            if not axes:
                continue
            registered = self.state['prices'].get(cid)
            if registered and next(iter(registered['methods'].values()))['axes'] == axes:
                continue
            self.register(case, axes)

    def advance(self, changed):
        updates = [self.answers.rows[k] for kind,k in changed
                   if kind.startswith('PREPARATION:') and k in self.answers.rows]
        if self.started:
            self.index(updates)
        else:
            updates = [r for r in updates if 'ended' in r]
        decisions = {r['request_id'] for r in self.state['decisions']}
        additions = []
        for row in updates:
            if row.get('screen'):
                decision = read(Path(row['directory'])/'artifacts/DECISION_RESULT.json')
                if decision['request_id'] not in decisions:
                    additions.append(decision)
        if additions:
            self.planner.record(new_decisions=additions)
        scientific = not self.started or any(not kind.startswith('PREPARATION:') for kind,k in changed)
        if not scientific and not additions and all(r['kind'] in ('PREPARATION:compile','PREPARATION:audit')
                                                   for r in updates):
            self.price_wave(self.last_results)
            return
        rows = list(self.search.allocations.values())
        current = {(item['physical_id'],item['axis']):item for item in self.state['direct']}
        indexed = self.indexed
        groups, projected = phase1_wave(indexed, rows, current)
        self.groups = decide_price_groups({k:c for k,c in indexed.items() if c['method']=='PR_DF'}, rows, current)
        leaders = {}
        for (method,cid), best in self.search.results.items():
            if best and method == 'PR_DF':
                key = best['M']
                if key not in leaders or best['cost'] < leaders[key]['cost']:
                    leaders[key] = dict(best, leads_horizon=True)
        results = dict(PR_DF=dict(by_configuration=rows, stop_reason=None,
                                  scaled_shots=dict(estimated_order=list(leaders.values()))))
        self.last_results = results
        if scientific:
            self.price_wave(results)
        added = self.adaptive.advance(dict(PR_DF=dict(by_configuration=projected)))
        self.cases.update((c['id'],c) for c in added)
        self.indexed.update((c['id'],dict(c,M=len(c['rounds'])-1)) for c in added)
        if not self.started or added or any(r['kind']=='PREPARATION:signal' for r in updates):
            self.signal_wave()
        if scientific or additions:
            self.determinations(rows)
        self.started = True

    def signal_wave(self):
        from .rpe_minimal_wave import prepare
        pending = [c for c in self.adaptive.seed if c['id'] not in self.adaptive.aliases
                   and any(f"signals/{cell['id']}.json" not in self.outputs for cell in c['rounds'])]
        self.dependencies = ()
        if pending:
            plan = dict(self.plan, cases=pending, designs=[])
            batches = rnd.batches(plan, self.root, self.worker, self.settings['batch_sizes'],
                                  dict(signal=True), common_priority=True, finish_small=True,
                                  outputs=self.outputs)
            for batch in batches:
                prepare(self.planner, plan, [((0, 1), batch, ())], cache=self.artifact_cache,
                        adapter_root=self.adapters.get("signal"))
                self.artifact_cache.publish()
        ranks = {}
        rnd.submit_adaptive_signals(self, self.plan, self.adaptive, self.root, self.worker, self.settings,
                                    self.budgets, set(), set(), {}, dynamic_ranks=ranks, outputs=self.outputs)
        for key, rank in ranks.items():
            if key in self.answers.pending:
                self.answers.pending[key]['priority'] = list(rank)
        for wave in self.adaptive.waves:
            for case in wave:
                cid = case['id']
                if (cid in self.adaptive.aliases or cid in self.adaptive.retired_ids
                        or cid in self.state.get('routes', {}) or cid in self.state['terminal_minima']):
                    continue
                names = [f"signals/{cell['id']}.json" for cell in case['rounds']]
                if all(name in self.outputs for name in names):
                    self.route(case, names)

    def route(self, case, names):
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
            execution_profile=dict(dp_workers=None, **self.state['round']['executor']))
        request = reference_hchain_q3(template, self.artifact_cache)
        self.artifact_cache.publish()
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
            entry = dict(configuration_id=cid, configuration=str(self.root/'cases'/cid/'CONFIGURATION.json'),
                         configuration_sha256=bundle['configuration']['sha256'],
                         signal_packet_sha256=bundle['signal_packet']['sha256'])
        record = {}
        from types import SimpleNamespace
        prices.register_prices(SimpleNamespace(retain=lambda path, data:record.update(data)),
                               self.plan, METHOD_LABELS[case['method']], entry, axes)
        self.planner.record(prices={cid:record})

    def determinations(self, rows):
        from .rpe_minimal_wave import screen
        from .rpe_minimal_store import interval
        from .rpe_method_optimizer import frac
        from .rpe_phase2_decision import capacity
        self.actions, result, _ = screen(self.cases, rows, self.state, self.plan['scope']['price_paths'],
                                         lambda key:frac(interval(self.answers.rows[key])[1]))
        slots = capacity(sum(n['cpu'] for n in self.planner.ops['nodes'].values()),
                         bool(self.matched_pending), self.state['policy'])
        if 'screen_files' not in self.planner.run:
            return
        offered = set()
        for rank, (_, action) in enumerate(self.actions):
            if len(offered) >= slots:
                break
            source = result['details'][action['allocation']]['job']
            key = self.decision(action, source, rank)
            if key in self.answers.pending:
                offered.add(key)
        for key in set(self.checks) - offered:
            self.answers.pending.pop(key, None)
        self.checks = offered

    def decision(self, action, source, rank):
        from types import SimpleNamespace
        from rpe_hchain_auto_screen import ScreenBackend
        from rpe_hchain_phase2_backend import decision_packet
        from .rpe_phase2_decision import digest
        from .rpe_minimal_store import interval
        row = self.answers.rows[source]
        directory = Path(row['directory'])
        request = read(directory/'REQUEST.json')
        cid = action['configuration_id']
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
            prior['MSE_upper'] = interval(row)[1]
        packet = decision_packet(self.state['plan'], self.cases[cid], action, request, prior, [])
        if action['kind'] == 'PRICE':
            packet['indices'] = [i for i in range(self.plan['scope']['price_paths'])
                                 if (action['physical_id'], i) not in self.paid]
        backend = ScreenBackend.__new__(ScreenBackend)
        backend.settings = self.settings
        backend.wave = SimpleNamespace(policy_id=digest(self.state['policy']))
        backend.screen_files = self.planner.run['screen_files']
        raw = backend.serialize(packet)
        sha = hashlib.sha256(raw).hexdigest()
        spec = backend.preparation(packet['plan'], action['kind'], sha)
        key = self.answers.offer(spec, priority=(self.plan['scope']['M']+1, rank), dependencies=[source])
        if key in self.answers.pending:
            self.artifact_cache.put({sha:base64.b64encode(raw).decode()})
            self.artifact_cache.publish()
        return key
