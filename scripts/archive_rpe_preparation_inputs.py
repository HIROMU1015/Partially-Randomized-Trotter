#!/usr/bin/env python3
"""Deduplicate the encoded Git objects of frozen preparation delivery bundles."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trottertracks.rpe_preparation_retention import (
    ArtifactCache, archive_bundle_ref, assemble_archive_bundle, file_sha256, publish_bundle,
    restore, restore_cache_bundle, verified_bundle,
)


from trottertracks.rpe_delivery_archive import (git, bundle_ranges, sync_path, pack_recipe,
    check_archive_destination, archive_inputs, archive_cache_bundles)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', action='append', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cache-directory', type=Path)
    parser.add_argument('--hash', action='append')
    parser.add_argument('--restore-cache', type=Path)
    args = parser.parse_args()
    try:
        if args.request and args.output and not (args.cache_directory or args.hash or args.restore_cache):
            receipt = archive_inputs(args.request, args.output.absolute())
        elif args.cache_directory and args.hash and args.restore_cache and not (args.request or args.output):
            receipt = {sha: restore_cache_bundle(args.restore_cache, sha, args.cache_directory) for sha in args.hash}
        elif args.cache_directory and args.hash and args.output and not (args.request or args.restore_cache):
            receipt = archive_cache_bundles(args.cache_directory, args.hash, args.output.absolute())
        else:
            parser.error('Provide request files and output, or cache directory, hashes and output or restore archive')
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Archive failed: {error}\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
