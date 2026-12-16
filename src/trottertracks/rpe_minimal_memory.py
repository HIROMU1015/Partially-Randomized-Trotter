"""H4 compile reservations. Only measured tree peaks train the shape curves."""
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path


def shape(cell):
    return cell['method'], cell['formula'], cell['prefix']


class CompileMemory:
    def __init__(self, cases):
        from .rpe_h4_q_extrapolation import probes
        self.cells = {}
        self.peaks = defaultdict(dict)
        self.bands = defaultdict(lambda: deque(maxlen=4096))
        self.floors = {}
        self.failures = Counter()
        self.fallback = set()
        # Pre-upgrade OUTCOME measurements, unavailable in the old compact index.
        path = Path(__file__).resolve().parents[2]/'scripts/rpe_minimal_h4_compile_peaks.json'
        for family, points in json.loads(path.read_bytes()):
            for units, peak in points:
                self.observe(tuple(family), units, peak)
        # Resolve also the untagged wrappers already running at the cutover.
        for case in cases:
            for cell in case['rounds']:
                if cell.get('method') != 'PR' or cell['id'] in self.cells:
                    continue
                self.cells[cell['id']] = family = shape(cell)
                for probe, _ in probes(cell):
                    self.cells[probe['id']] = family

    def observe(self, family, units, peak, serial=False):
        # Keep the largest size and peak in each power-of-two size range.
        band = family, units.bit_length(), serial
        self.bands[band].append(peak)
        self.floors.pop(band, None)
        points = self.peaks[family, serial]
        bucket = units.bit_length()
        n, m = points.get(bucket, (0, 0))
        points[bucket] = max(units, n), max(peak, m)
        self.failures.pop(family, None)

    def ingest(self, row):
        if not row.get('price_units') or not row.get('peak_tree_bytes'):
            return
        family = row.get('compile_shape')
        if not family and row.get('outputs'):
            family = self.cells.get(Path(row['outputs'][0]).stem.rsplit('-', 1)[0])
        if family:
            self.observe(tuple(family), row['price_units'], row['peak_tree_bytes'],
                         row.get('serial_axes', False))

    def fallback_after(self, signals):
        return self.fallback | {family for family, count in Counter(signals).items()
                                if self.failures[family] + count >= 2}

    def predict(self, family, units, serial=False):
        points = self.peaks.get((family, serial))
        if not points:
            return None
        bucket = units.bit_length()
        higher = min((b for b in points if b >= bucket), default=max(points))
        size, peak = points[higher]
        return peak if units <= size else (peak*units + size-1)//size

    def floor(self, family, units, serial, fallback, margin):
        key = family, units.bit_length(), serial
        if key not in self.bands:
            return fallback
        if key not in self.floors:
            data = sorted(self.bands[key])
            self.floors[key] = data[int(.95*(len(data)-1))]
        return math.ceil(self.floors[key]*margin)

    def reservation(self, family, units, floor, old, margin, capacity, probe=False, bands=False):
        if family in self.fallback:
            return old, False
        common = floor
        if bands:
            floor = self.floor(family, units, False, common, margin)
        peak = self.predict(family, units)
        if not peak:
            single = self.predict(family, units, True)
            if bands:
                floor = self.floor(family, units, True, common, margin)
            if single and (probe or old > capacity/5):
                return max(floor, math.ceil(single*margin)), True
            if probe:
                reference = self.predict(('PR', '4th(m5_best)', 0), units)
                if reference:
                    return max(floor, math.ceil(reference*margin)), True
            return old, False
        parallel = max(floor, math.ceil(peak*margin))
        if parallel <= capacity/5:
            return parallel, False
        # One parent and one axis instead of two. Keep the same safety margin.
        single = self.predict(family, units, True)
        if bands:
            floor = self.floor(family, units, True, common, margin)
        return max(floor, math.ceil(single*margin if single else parallel*.60)), True
