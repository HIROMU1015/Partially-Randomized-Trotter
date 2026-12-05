"""Prepare an exploratory H4 PLAN from a fixed scoped PLAN and PR-DF locators."""
import argparse
import json
from pathlib import Path
import sys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from trottertracks.rpe_h4_raw_inputs import REQUEST_INDEX, exploratory_plan, verify_scoped_index

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--requests', type=Path, help='JSON map from planned PR-DF cell IDs to fixed request locators')
    parser.add_argument('--prefix-inputs', type=Path,
                        help='JSON map from PR-DF prefixes to fixed configuration and optional tail_descriptor locators')
    parser.add_argument('--provider-root', type=Path, default=Path(__file__).resolve().parents[1],
                        help='Git checkout containing the fixed prefix inputs')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    fixed = json.loads(args.plan.read_bytes())
    requests = json.loads(args.requests.read_bytes()) if args.requests else {}
    prefixes = json.loads(args.prefix_inputs.read_bytes()) if args.prefix_inputs else None
    plan, index = exploratory_plan(fixed, requests, prefix_inputs=prefixes)
    if prefixes is not None:
        verify_scoped_index(plan, index, args.provider_root)
    args.output.mkdir()
    (args.output/'PLAN.json').write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n')
    if index is not None:
        (args.output/REQUEST_INDEX).write_text(json.dumps(index, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
