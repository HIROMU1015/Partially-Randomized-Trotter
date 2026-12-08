"""Separate the PBS controller's implementation from its fixed evidence checkout.

Only the independent controller process and its report renderer bind this
context. Scientific provider subprocesses keep their own pinned entry points.
"""
import os
from pathlib import Path

fixed_root = None
release_source = None


def bind(root, source):
    global fixed_root, release_source
    fixed_root = Path(root).resolve()
    release_source = source


def independent_pbs():
    return bool(release_source and os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1'
                and os.environ.get('RPE_PBS_Q3_ALLOCATION_DIR') and os.environ.get('PBS_JOBID'))

