"""Stage immutable inputs in a private, disposable work directory."""
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

from .rpe_preparation_artifacts import artifact_hash, hchain_q3_hashes


def local_dir(root, node):
    base = Path(os.environ.get('RPE_LITE_LOCAL', tempfile.gettempdir()))
    # Isolate independent owners and successive RUNs in a shared /tmp.
    tag = hashlib.sha256(f'{root}:{node}'.encode()).hexdigest()[:20]
    return base/f'rpe-lite-{os.getuid()}'/tag


def stage_inputs(req, shared, work, published=None):
    digests = (req['preparation']['inputs'] if 'preparation' in req else hchain_q3_hashes(req))
    private = work/'input-cas'
    for sha in set(digests.values()):
        artifact_hash(sha)
        destination = private/sha[:2]/sha
        destination.parent.mkdir(exist_ok=True, parents=True)
        try:
            shutil.copyfile(shared/sha[:2]/sha, destination)
        except FileNotFoundError:
            if published is None:
                raise
            shutil.copyfile(published/sha, destination)
    return private
