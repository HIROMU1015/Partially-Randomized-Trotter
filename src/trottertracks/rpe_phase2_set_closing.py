"""Aggregate one price window from the current, non-dominated allocations."""


def outside_window(lower, upper):
    """Use the same strict boundary for Q3 deferral and set membership."""
    return lower > upper


def unresolved_head(rows, done, passed):
    """Match Precision.head: an inconclusive first grid job blocks later V2s."""
    head = min((a for a, _ in rows if a.get('smallest_grid_k') is not None
                and a['status'] in (passed, 'INCONCLUSIVE')),
               key=lambda a: a['smallest_grid_k'], default=None)
    return bool(head and not head.get('conflicting_results') and head['status']=='INCONCLUSIVE'
                and done.get(head.get('job'))=='INCONCLUSIVE')


def unpriced_kind(passed, finished):
    return 'passed' if passed else 'inconclusive' if finished else 'pending'


class Window:
    def __init__(self, cid, job, upper, rows):
        self.cid, self.job, self.upper = cid, job, upper
        self.leader_lo = next((lo for a, (_,lo,_,_) in rows or () if a.get('job')==job), None)
        self.low = self.leader_lo
        self.members = []
        self.uncertain = []
        self.blockers = dict(unpriced=0, below=0, v2=0)
        self.unpriced_breakdown = dict(passed=0, inconclusive=0, pending=0)

    def add(self, cid, a, lo, hi, passed, finished, blocked_head=False):
        """The leader belongs to the set but never blocks its own window."""
        job = a.get('job')
        leader = (cid, job) == (self.cid, self.job)
        if not leader and outside_window(lo, self.upper):
            return None
        reason = None
        if leader or (passed and hi is not None):
            dest = self.members
        elif hi is None:
            reason = 'unpriced'
            self.unpriced_breakdown[unpriced_kind(passed, finished)] += 1
        elif self.leader_lo is not None and hi < self.leader_lo:
            reason = 'below'
        elif (finished or blocked_head) and self.leader_lo is not None:
            dest = self.uncertain
        else:
            reason = 'v2'
        if (passed and hi is not None) or leader or reason=='below':
            self.low = lo if self.low is None else min(self.low, lo)
        if reason:
            self.blockers[reason] += 1
        else:
            dest.append(dict(cid=cid, job=job, M=a['M'], lower=str(lo),
                             upper=str(self.upper if leader else hi)))
        return reason

    def report(self):
        return dict(lower=str(self.low) if self.low is not None else None,
                    upper=str(self.upper), members=self.members, uncertain=self.uncertain,
                    blockers=self.blockers, unpriced_breakdown=self.unpriced_breakdown)
