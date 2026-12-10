#!/usr/bin/env python3
"""Summarize CONTROLLER_STATUS.json files written by RPE controllers.

Each controller replaces ``CONTROLLER_STATUS.json`` beside its
``PROGRESS.jsonl`` at most every 15 s. On PBS the part directories are on the
shared filesystem, so one ``cat`` on the login node is enough; no compute-node
attachment and no queue-database read is needed::

    ssh prism 'cat RUN_ROOT/independent-search/parts/*/CONTROLLER_STATUS.json' \\
        | python scripts/show_rpe_controller_status.py -

Local paths can be given instead of ``-``. ``--json`` prints the documents.
Ages are measured on the controller node's clock when the file was written;
``written`` shows that time, so a stale file is visible without comparing clocks.
"""
import argparse
import json
import sys

# A waiting selector reserves its standby within seconds of each dry-check
# result. Without a refill for this long while standby remains, flag it.
STALL_SECONDS = 120


def documents(text):
    decoder = json.JSONDecoder()
    index = 0
    while True:
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            return
        value, index = decoder.raw_decode(text, index)
        yield value


def age(entry, name):
    value = entry.get(name + '_age_seconds')
    return '-' if value is None else f'{value / 60:.1f} min'


def selector_lines(method, note):
    lines = [f'  {method}: {note.get("phase", "?")} for {age(note, "phase")}'
             f'; standby {note.get("standby_remaining", "-")}'
             f', queued {note.get("queued_speculative", "-")} speculative/{note.get("queued_demand", "-")} demand'
             f', last refill {age(note, "last_refill")} ago (+{note.get("last_refill_added", 0)}'
             f', total {note.get("refilled_total", 0)})'
             + (', awaiting dry-checks' if note.get('awaiting_dry_checks') else '')
             + (', budget reserved' if note.get('budget_reserved') else '')]
    wait = note.get('small_point_wait')
    if wait:
        lines.append(f'    small-point wait {age(note, "small_point_wait")} ago: M={wait.get("blocking_M")}'
                     f' k={wait.get("blocking_grid_k")} {wait.get("reason")}'
                     f' blockers={wait.get("blockers_at_point")} config={str(wait.get("blocking_configuration"))[:12]}')
    policy = note.get('search_policy')
    if policy:
        lines.append('    policy ' + ' '.join(f'{key}={value}' for key, value in policy.items()))
    refill_age = note.get('last_refill_age_seconds', note.get('phase_age_seconds'))
    if (note.get('phase') == 'AWAITING_INPUTS' and note.get('standby_remaining')
            and not note.get('awaiting_dry_checks') and not note.get('budget_reserved')
            and refill_age is not None and refill_age > STALL_SECONDS):
        lines.append('    WARNING standby is not being reserved during the input wait')
    return lines


def percent(value):
    return '-' if value is None else f'{100 * value:.1f}%'


def progress_lines(key, entry):
    """Advisory search progress; counts, not a fraction of remaining time."""
    if 'configurations' in entry:
        counts = entry['configurations']
        return [f'  progress {key}: {percent(entry.get("settled_fraction"))} of {entry.get("total")} configurations'
                f' settled ({age(entry, "observed")} ago); '
                + ', '.join(f'{name} {count}' for name, count in counts.items())]
    return [f'  progress {key}: {entry.get("closed")}/{entry.get("families")} families closed'
            f' ({percent(entry.get("closed_fraction"))}), κ points {percent(entry.get("kappa_point_fraction"))}'
            f' (settled {entry.get("kappa_points_settled")}, remaining about'
            f' {entry.get("kappa_points_remaining_estimate")}, without bound {entry.get("families_without_bound")}'
            f', unassessed {entry.get("unassessed")}; {age(entry, "observed")} ago)',
            f'    by status {entry.get("by_status")}']


def summary(status):
    controller = status.get('controller', {})
    written = status.get('written', {})
    environment = controller.get('environment', {})
    lines = [f'{controller.get("hostname")} pid={controller.get("pid")} {controller.get("run_dir")}',
             f'  written {written.get("UTC")} (node clock), sequence {status.get("sequence")}'
             f', RPE_PBS_INDEPENDENT_PREPARATION={environment.get("RPE_PBS_INDEPENDENT_PREPARATION")}']
    for method, note in status.get('selectors', {}).items():
        lines.extend(selector_lines(method, note))
    for key, entry in status.get('search_progress', {}).items():
        lines.extend(progress_lines(key, entry))
    queue = status.get('queue')
    if queue is None:
        lines.append('  queue: not observed yet')
    else:
        lines.append(f'  queue observed {age(queue, "observed")} before writing: active {queue.get("active")}'
                     f'/{queue.get("capacity")}; queued-task reasons {queue.get("queued_task_reasons")}')
        for method, states in queue.get('active_jobs', {}).items():
            lines.append(f'    {method}: ' + ', '.join(f'{state} {count}' for state, count in sorted(states.items())))
        for host, observation in queue.get('hosts', {}).items():
            lines.append(f'    host {host}: idle_reason={observation.get("idle_reason")}'
                         f' owned={observation.get("owned")} fresh_free_slots={observation.get("fresh_free_slots")}')
        for row in queue.get('longest_running_preparations', [])[:3]:
            lines.append(f'    preparation {row["stage"]} {row["job_id"][:12]} {row["state"]}'
                         f' for {row["running_seconds"] / 60:.1f} min on {row["host"]}')
    for host, offer in status.get('hosts', {}).items():
        live = offer.get('live_headroom') or {}
        lines.append(f'  worker {host}: offer {offer.get("offer", {}).get("stage")}'
                     f' slots={offer.get("offer", {}).get("slots")} wait={live.get("wait")}'
                     f' available_cpu={live.get("available_cpu")} observed_cpu={live.get("observed_cpu_cores")}')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('paths', nargs='+', help="CONTROLLER_STATUS.json paths, or '-' for standard input")
    parser.add_argument('--json', action='store_true', help='print the documents instead of a summary')
    args = parser.parse_args(argv)
    statuses = []
    for path in args.paths:
        if path == '-':
            text = sys.stdin.read()
        else:
            with open(path) as stream:
                text = stream.read()
        statuses.extend(documents(text))
    for status in statuses:
        print(json.dumps(status, indent=2) if args.json else summary(status))
    return 0 if statuses else 1


if __name__ == '__main__':
    sys.exit(main())
