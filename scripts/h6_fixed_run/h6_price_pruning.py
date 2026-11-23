"""Prune pending prices using exact nonnegative contributions to the scoped RZ objective."""

from collections import defaultdict
from fractions import Fraction

from h6_scope import enc, exact, group_key, read


def design_key(design):
    first = next(iter(design["anchors"]), design.get("reference"))
    return group_key(dict(first, actual_step=design["target_step"]))


def select_cases(plan, cases):
    """Keep the price dependencies of the selected cases, including shared model probes."""
    keys = {group_key(cell) for case in cases for cell in case["rounds"]}
    used = {cell["id"] for case in cases for cell in case["rounds"]}
    designs = []
    for design in plan["designs"]:
        if design_key(design) not in keys:
            continue
        if design["mode"] == "DIRECT":
            design = dict(design, anchors=[cell for cell in design["anchors"] if cell["id"] in used])
        designs.append(design)
    return dict(plan, cases=cases, designs=designs)


def price_cells(plan):
    return {
        cell["id"]: cell
        for design in plan["designs"]
        for cell in (*design["anchors"], design["holdout"])
        if cell is not None
    }


def path_count(plan, cell):
    return plan["scope"]["price_paths"] if cell["method"] == "PR" else 1


def pruning_state(run, owner):
    path = run / "PRICE_PRUNING.json"
    if not path.exists():
        return dict(scope_owner=owner, incumbents={}, excluded={}, skip_price_cells=[])
    state = read(path)
    if state["scope_owner"] != owner:
        raise ValueError("Price pruning belongs to a different scope")
    return state


class PricePruning:
    """Compute lower bounds from verified receipts of the fixed price cohort."""

    def __init__(self, plan, run, minimum_shots, threshold, receipt_counts, write, *, approximation=None):
        self.plan = plan
        self.run = run
        self.minimum_shots = minimum_shots
        self.threshold = threshold
        self.receipt_counts = receipt_counts
        self.write = write
        self.state = pruning_state(run, plan["owner"])
        self.approximation = approximation
        self.needs_estimate_check = approximation is not None
        if approximation is not None:
            approximation.publish(self.state["excluded"])
        self.cases = {case["id"]: case for case in plan["cases"]}
        self.price_inputs = price_cells(plan)
        self.receipt_inputs = {
            f"{cid}-{index}": (cell, index)
            for cid, cell in self.price_inputs.items()
            for index in range(path_count(plan, cell))
        }
        self.dependencies = {}
        for design in plan["designs"]:
            if design["mode"] == "DIRECT":
                continue
            self.dependencies[design_key(design)] = {
                cell["id"] for cell in (*design["anchors"], design["holdout"]) if cell is not None
            }
        self.seen = set()
        self.partial_prices = defaultdict(Fraction)
        self.observed_paths = defaultdict(int)

    def update(self, results=None):
        incumbents = self.state["incumbents"]
        excluded = self.state["excluded"]
        changed = False
        for method, result in (results or {}).items():
            best = result.get("scaled_shots", {}).get("all_M_best")
            if best is None:
                continue
            cid = best["configuration_id"]
            if (cid not in self.cases or self.cases[cid]["method"] != method or cid in excluded
                    or best["M"] != self.plan["scope"]["M"]
                    or exact(best["MSE_upper"]) > self.threshold):
                raise ValueError("Price pruning incumbent is outside its feasible method scope")
            if method not in incumbents or exact(best["cost"]) < exact(incumbents[method]["cost"]):
                incumbents[method] = dict(configuration_id=cid, cost=enc(best["cost"]),
                                          MSE_upper=enc(best["MSE_upper"]),
                                          N_X=best["N_X"], N_Y=best["N_Y"])
                changed = True
        if self.approximation is not None and self.approximation.set_incumbent(incumbents):
            changed = True
        if not incumbents and (self.approximation is None or self.approximation.reference is None):
            return set(excluded)

        incumbent_changed = changed
        changed = changed or self.needs_estimate_check
        for path in (self.run / "prices").glob("*.json"):
            if path.stem in self.seen or path.stem not in self.receipt_inputs:
                continue
            cell, index = self.receipt_inputs[path.stem]
            try:
                counts = self.receipt_counts(self.plan, cell, path, index)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            self.partial_prices[cell["id"]] += Fraction(sum(counts.values()), path_count(self.plan, cell))
            self.seen.add(path.stem)
            self.observed_paths[cell["id"]] += 1
            changed = True
        if not changed:
            return set(excluded)
        self.needs_estimate_check = False

        updated = False
        retained = []
        for cid, case in self.cases.items():
            if cid in excluded:
                continue
            incumbent = incumbents.get(case["method"])
            reason = None
            if incumbent is not None and incumbent["configuration_id"] != cid:
                lower = sum(self.partial_prices.get(cell["id"], 0) * self.minimum_shots[cell["m"]]
                            for cell in case["rounds"])
                if lower > exact(incumbent["cost"]):
                    reason = dict(lower_bound_RZ=enc(lower), incumbent=incumbent)
            if reason is None and self.approximation is not None and cid in self.approximation.estimates:
                registered = (self.run / "cases" / cid / "REGISTERED_PRICES.json").is_file()
                if any(item["configuration_id"] == cid for item in incumbents.values()):
                    registered = True
                reason = self.approximation.reason(cid, registered)
            if reason is not None and self.has_missing_price(case):
                excluded[cid] = dict(method=case["method"], **reason)
                updated = True
                continue
            retained.append(case)
        if updated:
            required = price_cells(select_cases(self.plan, retained))
            self.state["skip_price_cells"] = sorted(self.price_inputs.keys() - required.keys())
        if updated or incumbent_changed:
            self.write(self.run / "PRICE_PRUNING.json", self.state)
            if self.approximation is not None:
                self.approximation.publish(excluded)
        return set(excluded)

    def has_missing_price(self, case):
        for cell in case["rounds"]:
            cid = cell["id"]
            required = self.dependencies.get(group_key(cell))
            if required is None:
                required = {cid} if cid in self.price_inputs else set()
            if any(self.observed_paths[key] < path_count(self.plan, self.price_inputs[key]) for key in required):
                return True
        return False
