"""Tree peaks for the first V2 pass, indexed by attributes known at dispatch."""
from bisect import bisect_left
from collections import Counter
from math import ceil


def bucket(molecule, case):
    """Return the fallback population and the finer reservation bucket."""
    method = case.get('method')
    prefix = case.get('prefix')
    pr = method == 'PR_DF'
    if (pr and not prefix) or method not in ('PR_DF', 'FULL_PF', 'TRUNCATED_PF'):
        return None, None
    group = method + '/' + case.get('formula', '')
    if molecule == 'H8':
        # Neighbouring splits share a maximum at the same horizon. Pool L_D >= 13.
        if pr:
            return group, (group, min(6, (prefix - 1) // 2), len(case.get('rounds', ())) - 1)
        return group, (group,)
    if pr:
        # Keep the steep change around L_D = 6 separate from both neighbours.
        return 'PR', (group, bisect_left((2, 5, 6, 7, 8, 10), prefix), len(case.get('rounds', ())) - 1)
    return 'PF', (group,)


class V2Memory:
    def __init__(self, molecule):
        self.molecule = molecule
        self.parents = Counter()
        self.peaks = Counter()
        self.counts = Counter()
        self.first_counts = Counter()
        self.first_peaks = Counter()

    def observe_first(self, case, peak):
        _, key = bucket(self.molecule, case)
        if key is not None and peak:
            self.first_counts[key] += 1
            self.first_peaks[key] = max(self.first_peaks[key], peak)

    def first_reservation(self, case, margin, fallback):
        _, key = bucket(self.molecule, case)
        if self.first_counts[key] < 20:
            return fallback
        return ceil(self.first_peaks[key] * margin)

    def observe(self, case, peak):
        parent, key = bucket(self.molecule, case)
        if key is not None and peak:
            self.parents[parent] = max(self.parents[parent], peak)
            self.peaks[key] = max(self.peaks[key], peak)
            self.counts[key] += 1

    def reservation(self, case, margin, default):
        parent, key = bucket(self.molecule, case)
        peak = self.peaks[key] if self.counts[key] >= 20 else self.parents[parent]
        return ceil(peak * margin) if peak else default


def v2_band(case):
    """Use the original H6 split bands for observed ratios, across horizons."""
    _, key = bucket('H6', case)
    if key:
        return '/'.join(map(str, key[:2]))


def backfill_bytes(task, ratios, assigned=None):
    """Charge a measured band only in the extra pool. Keep the original lease."""
    size = task['memory']
    # A same-number revision can race a launch. The marker has the actual
    # lease, the inbox copy only supplies the first-pass label.
    label = assigned or task
    if ratios and label.get('v2_band') and label.get('precision_adapter') and not label.get('diagnostic'):
        ratio = ratios.get('V2', {}).get(label['v2_band'], 1)
        return ceil(size * ratio) if 0 < ratio < float("inf") else size
    if ratios and task.get('kind') in ('PREPARATION:compile', 'PREPARATION:audit'):
        for limit, ratio in ratios.get(task['kind'], ()):
            if size <= limit * 2**30:
                return ceil(size * ratio) if 0 < ratio < float("inf") else size
    return size
