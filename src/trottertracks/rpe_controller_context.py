"""Separate the PBS controller's implementation from its fixed evidence checkout.

Only the independent controller process and its report renderer bind this
context. Scientific provider subprocesses keep their own pinned entry points.
"""
from pathlib import Path

fixed_root = None
release_source = None


def bind(root, source):
    global fixed_root, release_source
    fixed_root = Path(root).resolve()
    release_source = source

