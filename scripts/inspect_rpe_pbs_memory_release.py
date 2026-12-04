"""Report a provisional PBS memory-pressure threshold from owned stop timings."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from trottertracks import rpe_pbs_attempt_control as attempt_control


def load_sample(attempt):
    owner = attempt_control.read(attempt/attempt_control.OWNER)
    if not owner or attempt_control.read(attempt/attempt_control.REQUEST) != owner:
        return None
    identity = {key:owner[key] for key in attempt_control.IDENTITY}
    if (attempt.parent.name, attempt.name) != (identity['job_id'], identity['attempt_id']):
        return None
    try:
        with (attempt/'TRANSPORT_TIMING.jsonl').open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if (isinstance(row, dict) and row.get('event') == attempt_control.MEMORY_RELEASE
                        and row.get('clock_id') == row.get('owner_clock_id') == owner['clock_id']
                        and row.get('pbs_job_id') == owner['pbs_job_id']
                        and all(row.get(k) == v for k, v in identity.items())):
                    return row
    except FileNotFoundError:
        pass
    return None


def readiness(samples, monitor_seconds, *, growth=None, jump=None, complete=True):
    groups = defaultdict(list)
    scopes = {'CGROUP_AND_HOST', 'PBS_DECLARED_LIMIT_AND_HOST'}
    unresolved = set()
    for sample in samples:
        clock_id, memory, scope = (sample.get(k) for k in ('owner_clock_id', 'allocation_memory_bytes', 'memory_scope'))
        groups[clock_id, memory, scope].append(sample)
        if scope not in scopes:
            unresolved.add((clock_id, memory))
    reports = []
    for (clock_id, memory, scope), rows in sorted(groups.items(), key=lambda item: str(item[0])):
        releases = []
        for row in rows:
            start, end = (row.get(k) for k in ('requested_monotonic', 'observed_monotonic'))
            if (scope in scopes and type(memory) is int and memory > 0
                    and row['status'] == 'HEADROOM_RECOVERED'
                    and all(type(t) in (int, float) and math.isfinite(t) for t in (start, end))
                    and 0 <= start < end):
                releases.append((start, end))
        # Stops in one drain can overlap and share the same recovered headroom.
        # Count the overlapping intervals only once as calibration evidence.
        episodes, episode_end = 0, -1
        for start, end in sorted(releases):
            if start > episode_end:
                episodes += 1
            episode_end = max(episode_end, end)
        report = dict(clock_id=clock_id, allocation_memory_bytes=memory, memory_scope=scope, samples=len(rows),
                      unconfirmed=len(rows)-len(releases), independent_episodes=episodes,
                      monitor_seconds=monitor_seconds, status='INSUFFICIENT_EVIDENCE')
        if releases:
            report['longest_request_to_headroom_seconds'] = max(end-start for start,end in releases)
        if complete and episodes >= 5 and not report['unconfirmed'] and (clock_id, memory) not in unresolved:
            # One supervisor polling interval and its full termination grace
            # remain accounted for even when the observed exits were quick.
            guard = max(attempt_control.STOP_GRACE_SECONDS+1,
                        report['longest_request_to_headroom_seconds']) + monitor_seconds
            report.update(status='PROVISIONAL_THRESHOLD', response_window_seconds=guard)
            if growth is not None and jump is not None:
                report['required_growth_headroom_bytes'] = math.ceil(jump + growth*guard)
        reports.append(report)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempts', type=Path, nargs='+', help='Exact worker attempt directories from a PBS spool')
    parser.add_argument('--monitor-seconds', type=float, required=True,
                        help='Upper observation delay of the intended pressure monitor')
    parser.add_argument('--growth-bytes-per-second', type=float, help='Conservative local growth rate')
    parser.add_argument('--jump-bytes', type=int, help='Local memory jump allowance, in bytes')
    args = parser.parse_args()
    growth, jump = args.growth_bytes_per_second, args.jump_bytes
    if (not math.isfinite(args.monitor_seconds) or args.monitor_seconds <= 0
            or (growth is None) != (jump is None)
            or growth is not None and (not math.isfinite(growth) or growth < 0 or jump < 0)):
        parser.error('Supply a positive monitoring delay and, optionally, both non-negative growth inputs')
    samples, missing = [], []
    observed = set()
    for attempt in args.attempts:
        row = load_sample(attempt)
        if row is None:
            missing.append(str(attempt))
        elif (identity := tuple(row[k] for k in attempt_control.IDENTITY)) not in observed:
            observed.add(identity)
            samples.append(row)
    reports = readiness(samples, args.monitor_seconds, growth=growth, jump=jump, complete=not missing)
    print(json.dumps(dict(reports=reports, missing_attempts=missing), indent=2))


if __name__ == '__main__':
    main()
