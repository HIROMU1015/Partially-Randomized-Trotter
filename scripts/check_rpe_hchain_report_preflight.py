#!/usr/bin/env python3
"""Read-only report cost check on an owning PBS node (no queue access)."""
import argparse
from pathlib import Path
import json
import sys
import time
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trottertracks.rpe_saved_report import (saved_report_path, saved_report_methods,
                                             resume_checkpoint)
from trottertracks.rpe_pbs_attempt_control import defer_rollover_reports


def integer_rates(digits):
    if hasattr(sys, 'set_int_max_str_digits'):
        sys.set_int_max_str_digits(0)
    # Synthetic non-scientific integer with the requested decimal length.
    value = (1 << int((digits-1)*3.321928094887362)) + 123456789
    rates = {}
    for mode, convert in [('decimal', str), ('hex', hex)]:
        durations = []
        for _ in range(3):
            before = time.perf_counter()
            encoded = convert(value)
            durations.append(time.perf_counter()-before)
        rates[mode] = dict(seconds=median(durations), bytes=len(encoded))
    return rates


def estimate(size, rates, decimal_fraction, io_mbps):
    """CPU-only digit conversion plus assumed sequential output bandwidth."""
    digit_bytes = size * decimal_fraction
    decimal = rates['decimal']
    hexa = rates['hex']
    count = digit_bytes / decimal['bytes']
    hex_size = size - digit_bytes + count * hexa['bytes']
    return dict(decimal_seconds=count*decimal['seconds'] + size/(io_mbps*1e6),
                hex_seconds=count*hexa['seconds'] + hex_size/(io_mbps*1e6),
                estimated_hex_bytes=round(hex_size))


def check(part, *, digits=60000, decimal_fraction=.86, io_mbps=100, uncompressed_bytes=None):
    path = Path(part) / 'ROUND_RESULT.json'
    saved = saved_report_path(path)
    try:
        size = saved.stat().st_size
    except FileNotFoundError:
        size = None
    methods = saved_report_methods(path)
    checkpoint = resume_checkpoint(path)
    old_handoff = 'UNKNOWN_NO_CURRENT_METHOD_STATE'
    if methods is not None:
        # A legacy sidecar has no prior/technical holds or allocation statuses.
        # Never falsely promise an open scaled scope would skip the old writer.
        if any(row.get('stop_reason') == 'UNRESOLVED_SCALED_SCOPE'
               and 'unresolved' not in row and checkpoint is None for row in methods.values()):
            old_handoff = 'UNKNOWN_LEGACY_SIDECAR_LACKS_HOLD_DETAIL'
        else:
            projected = {name: dict(row, by_configuration=row.get('unresolved', []))
                         for name, row in methods.items()}
            old_handoff = 'DEFER' if defer_rollover_reports(projected, ledger_replayed=True) else 'FULL'
    raw_size = uncompressed_bytes if uncompressed_bytes is not None else (
        size if saved.suffix != '.gz' else None)
    rates = integer_rates(digits)
    return dict(report=str(saved), saved_bytes=size,
                compressed=saved.suffix == '.gz', legacy_handoff=old_handoff,
                legacy_user_stop='FULL', new_nonterminal_stop='CHECKPOINT_ONLY_SYNC',
                methods={name: dict(stop_reason=row.get('stop_reason'),
                                    execution_holds=len(row.get('execution_holds', [])),
                                    prior_holds=len(row.get('prior_q3_holds', [])),
                                    technical_recovery=len(row.get('scaled_shots', {}).get('technical_recovery', [])),
                                    unresolved_configurations=len(row.get('unresolved', [])))
                         for name, row in (methods or {}).items()},
                sample_decimal_digits=rates['decimal']['bytes'], sample=rates,
                assumed_decimal_fraction=decimal_fraction, assumed_io_MBps=io_mbps,
                estimate=None if raw_size is None else estimate(raw_size, rates, decimal_fraction, io_mbps),
                warning=('Compressed size alone cannot estimate uncompressed write time; supply --uncompressed-bytes.'
                         if size is not None and raw_size is None else
                         'Large report: estimate only, not a drain-time guarantee; choose handoff manually.'
                         if size and size >= 64*1024**2 else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', type=Path)
    parser.add_argument('--digits', type=int, default=60000)
    parser.add_argument('--decimal-fraction', type=float, default=.86)
    parser.add_argument('--io-mbps', type=float, default=100)
    parser.add_argument('--uncompressed-bytes', type=int)
    args = parser.parse_args()
    if not (1000 <= args.digits <= 300000 and 0 <= args.decimal_fraction <= 1 and args.io_mbps > 0
            and (args.uncompressed_bytes is None or args.uncompressed_bytes >= 0)):
        parser.error('invalid estimate assumptions')
    print(json.dumps(check(args.part, digits=args.digits, decimal_fraction=args.decimal_fraction,
                           io_mbps=args.io_mbps, uncompressed_bytes=args.uncompressed_bytes),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
