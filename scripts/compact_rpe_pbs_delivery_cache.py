#!/usr/bin/env python3
"""Compact unreferenced delivery-cache bundles of an ended independent PBS part.

Run on the allocated compute node. Preserve the original REQUEST/receipts,
every pending or queued hash, and the exact original bundle bytes.
The manual preview/apply operates on the central delivery cache; pressure-driven
shared worker cache repair is handled by ordinary molecule maintenance.
"""
import argparse
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trottertracks.rpe_pbs_delivery_retention import (compact, candidates, require_ended,
    referenced_hashes, protected_delivery_hashes, worker_duplicate)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=Path, required=True)
    parser.add_argument('--max-bundles', type=int, default=24)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--preserve-referenced', action='store_true',
                        help='Cold-archive ended request delivery bytes (requires the new lazy cache reader). Never removes UNKNOWN or raw output data.')
    args = parser.parse_args()
    if args.max_bundles < 2:
        parser.error('Use a batch of at least two bundles')
    print(json.dumps(compact(args.part,max_bundles=args.max_bundles,apply=args.apply,
                             preserve_referenced=args.preserve_referenced,reconcile_shared=False)))


if __name__ == '__main__':
    main()
