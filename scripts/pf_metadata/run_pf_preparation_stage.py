"""Read compact controller-local PF inputs before calling the fixed stage.

The historical PF launcher selects the entry by basename. Distributed workers
continue to receive the original, independently fingerprinted script.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def resolve_metadata_input(root, request):
    reference = request['plan_ref']
    relative = Path(reference['path'])
    root = Path(root).resolve()
    path = root/relative
    folder = root/request['relative_output']
    if ('value' in request or relative.is_absolute() or '..' in relative.parts
            or relative.name != 'PLAN.json' or path.resolve() != path
            or not folder.resolve().is_relative_to(path.parent)):
        raise ValueError('Invalid PF metadata plan reference')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference['sha256']:
        raise ValueError('PF metadata plan hash differs')
    return dict(value=json.loads(raw), **{key: item for key, item in request.items() if key != 'plan_ref'})


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_pf_preparation_stage as stage

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider-root', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--saved-price-index', type=Path)
    args = parser.parse_args()
    provider = stage.load_provider(args.provider_root)
    request = resolve_metadata_input(args.provider_root, provider.load(args.input))
    if args.saved_price_index is not None:
        stage.saved_price_helpers()['use_saved_prices'](args.saved_price_index)
    provider.write(args.output, stage.run(provider, request))


if __name__ == '__main__':
    main()
