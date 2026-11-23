"""Use H8-specific provisional RZ prices alongside the receipt-based lower bound."""

from h6_scope import digest, enc, exact, read


FORECAST = "H8_PURE_RTE_ESTIMATES.json"
RECORD = "PURE_RTE_COST_SCREEN.json"
SCHEMA = "H8_PURE_RTE_STRUCTURAL_COST_V1"
INCUMBENT_MULTIPLIER = 2


def comparison_id(plan):
    fields = ("binding", "target", "compiler", "scope", "cases", "designs")
    return digest({key: plan[key] for key in fields})


def is_pure_rte(case):
    return (case["method"], case["formula"], case["prefix"], case["K"]) == ("PR_DF", "2nd", 0, 2)


class PureRTECost:
    def __init__(self, forecast, plan, run, minimum_shots, mse_limit, write):
        if (forecast["schema"] != SCHEMA or forecast["comparison_id"] != comparison_id(plan)
                or forecast["minimum_shots_XY"] != [n for n in minimum_shots for _ in ("X", "Y")]):
            raise ValueError("H8 pure-RTE estimate uses a different comparison scope")
        binding = plan["binding"]
        if (binding["system"], binding["geometry"], binding["basis"], binding["rank"]) != (
                "H8", "linear_1Angstrom", "STO-3G", 28):
            raise ValueError("Pure-RTE estimates require the fixed H8 DF28 input")
        self.path = run / RECORD
        self.write = write
        self.forecast = forecast
        self.owner = plan["owner"]
        self.source_hash = digest(forecast)
        self.reference = None
        cases = {case["id"]: case for case in plan["cases"]}
        self.estimates = {}
        for row in forecast["estimates"]:
            cid, price = row["configuration_id"], row["estimated_total_RZ"]
            if cid in self.estimates or cid not in cases or not is_pure_rte(cases[cid]):
                raise ValueError("H8 pure-RTE estimate has an invalid candidate")
            if price is not None and exact(price) <= 0:
                raise ValueError("H8 pure-RTE price must be positive")
            self.estimates[cid] = row
        if self.path.exists():
            previous = read(self.path)
            if previous["scope_owner"] != self.owner or previous["forecast_sha256"] != self.source_hash:
                raise ValueError("H8 pure-RTE decision belongs to a different deployment")
            self.reference = previous["incumbent"]
        elif forecast["incumbent"] is not None:
            reference = forecast["incumbent"]
            self.reference = dict(reference, cost=reference["total_RZ"])
        if self.reference is not None:
            validate = self.reference
            cid = validate["configuration_id"]
            if (cid not in cases or cases[cid]["method"] != validate["method"]
                    or not 0 <= exact(validate["MSE_upper"]) <= mse_limit
                    or exact(validate["cost"]) <= 0):
                raise ValueError("H8 pure-RTE estimates require an MSE-feasible reference")

    def set_incumbent(self, incumbents):
        if self.reference is not None or not incumbents:
            return False
        method, best = min(incumbents.items(), key=lambda entry: exact(entry[1]["cost"]))
        self.reference = dict(best, method=method)
        return True

    def cutoff(self):
        return None if self.reference is None else INCUMBENT_MULTIPLIER * exact(self.reference["cost"])

    def reason(self, cid, registered):
        row = self.estimates.get(cid)
        cap = self.cutoff()
        if row is None or cap is None or registered or cid == self.reference["configuration_id"]:
            return None
        price = row["estimated_total_RZ"]
        if price is None or exact(price) <= cap:
            return None
        return dict(kind="ESTIMATE_ONLY_COMPILATION_SKIPPED", approximate_total_RZ=enc(price),
                    compilation_skip_threshold_RZ=enc(cap), incumbent=self.reference)

    def publish(self, excluded):
        cap = self.cutoff()
        entries = {}
        for cid, row in self.estimates.items():
            price = row["estimated_total_RZ"]
            if cid in excluded:
                status = excluded[cid].get("kind", "RECEIPT_LOWER_BOUND_COMPILATION_SKIPPED")
            elif price is None:
                status = "ESTIMATE_UNAVAILABLE"
            elif cap is None:
                status = "NO_MSE_FEASIBLE_INCUMBENT"
            else:
                status = "RETAINED"
            entries[cid] = dict(row, status=status)
        self.write(self.path, dict(scope_owner=self.owner, schema=SCHEMA, forecast_sha256=self.source_hash,
                                  incumbent=self.reference, incumbent_cost_multiplier=INCUMBENT_MULTIPLIER,
                                  compilation_skip_threshold_RZ=None if cap is None else enc(cap),
                                  source=self.forecast["source"], model=self.forecast["model"],
                                  minimum_shots_XY=self.forecast["minimum_shots_XY"], estimates=entries))
