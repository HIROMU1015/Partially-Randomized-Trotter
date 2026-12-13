#!/usr/bin/env python3
"""Add shared preparation acquisition to a fixed PBS Q3-collection zipapp."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
PBS_TRANSPORT = 'trottertracks/_collection_pbs_worker.py'
Q3_TRANSPORT = 'trottertracks/_collection_q3_worker.py'
PREPARATION = 'trottertracks/_pipeline_pbs_preparation_batch.py'
COMMON_MODULES = {
    # Every member has a release source (2026-12-10). Pinned base copies had
    # kept the 7a98 package lanes, the 63ef finite-support CPU learning and
    # the 8afc compact result names off the nodes.
    'trottertracks/_collection_pbs_worker.py': '_pipeline_pbs_worker.py',
    'trottertracks/_collection_q3_worker.py': '_pipeline_pbs_q3_worker.py',
    'trottertracks/_pipeline_q3_resources.py': 'rpe_q3_resources.py',
    'trottertracks/_pipeline_host_profiles.py': 'rpe_host_profiles.py',
    'trottertracks/_pipeline_q3_coordinator.py': 'rpe_q3_coordinator.py',
    'trottertracks/_pipeline_release_deployment.py': '_pipeline_release_deployment.py',
    'trottertracks/rpe_dry_check_recovery.py': 'rpe_dry_check_recovery.py',
    'trottertracks/rpe_pbs_paths.py': 'rpe_pbs_paths.py',
    'trottertracks/rpe_pbs_offline.py': 'rpe_pbs_offline.py',
    'trottertracks/rpe_pbs_ledger.py': 'rpe_pbs_ledger.py',
    'trottertracks/rpe_pbs_ledger_journal.py': 'rpe_pbs_ledger_journal.py',
    'trottertracks/rpe_pbs_ledger_lifecycle.py': 'rpe_pbs_ledger_lifecycle.py',
    'trottertracks/rpe_hchain_science_versions.py': 'rpe_hchain_science_versions.py',
    'trottertracks/rpe_hchain_mapper.py': 'rpe_hchain_mapper.py',
    'trottertracks/rpe_pbs_attempt_control.py': 'rpe_pbs_attempt_control.py',
    'trottertracks/rpe_pbs_release_interruption.py': 'rpe_pbs_release_interruption.py',
    'trottertracks/rpe_process_tags.py': 'rpe_process_tags.py',
    'trottertracks/_pbs_storage_report.py': 'rpe_worker_storage.py',
    'trottertracks/_pipeline_preparation_artifacts.py': 'rpe_preparation_artifacts.py',
    # The standalone HEXZ codec (RPE_HEXZ_V1) for HCHAIN_RESULT.json.hexz and HEXZ archives.
    'trottertracks/rpe_hexz.py': 'rpe_hexz.py',
    'trottertracks/rpe_q3_retention.py': 'rpe_q3_retention.py',
}


def bundled_sources(root=ROOT):
    """Launcher members that a build takes from the release checkout, by their source file."""
    root = Path(root)
    return {**{member: root/'src/trottertracks'/name for member, name in COMMON_MODULES.items()},
            '__main__.py': root/'scripts/run_rpe_pbs_storage_worker.py',
            PREPARATION: root/'src/trottertracks/rpe_pbs_preparation_batch.py'}


def stale_bundled_modules(launcher, root):
    """Members of an existing launcher that differ from the release checkout at ``root``.

    The launcher's own copies take precedence over the transport checkout,
    so a release that changes them without rebuilding it does not run them
    (2026-12-10: the 7a98 package lanes and the 5798 report reader).
    """
    from zipfile import ZipFile
    with ZipFile(launcher) as bundle:
        names = set(bundle.namelist())
        return sorted(member for member, source in bundled_sources(root).items()
                      if member in names and bundle.read(member) != Path(source).read_bytes())


def build(base, base_sha256, output_directory, python):
    if not Path(python).is_absolute() or any(c.isspace() for c in str(python)):
        raise ValueError('Use an absolute PBS Python path without whitespace')
    original = Path(base).read_bytes()
    if hashlib.sha256(original).hexdigest() != base_sha256:
        raise ValueError('PBS worker base hash differs')
    result = io.BytesIO()
    result.write(f'#!{python}\n'.encode())

    def write(target, name, content):
        target.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)

    with ZipFile(io.BytesIO(original)) as source, ZipFile(result, 'w', ZIP_DEFLATED) as target:
        transport = source.read(PBS_TRANSPORT)
        if (b'batch_q3_completions' not in transport or b'def _pump_collection(' not in transport
                or b'def _launch_buffered(' not in transport
                or b'pbs_evidence_status_batch' not in source.read(Q3_TRANSPORT)):
            raise ValueError('Expected the PBS worker with batched Q3 result collection')
        for item in sorted(source.namelist()):
            if item in COMMON_MODULES:
                write(target, item, (ROOT/'src/trottertracks'/COMMON_MODULES[item]).read_bytes())
            elif item not in ('__main__.py', PREPARATION):
                write(target, item, source.read(item))
        for item in sorted(COMMON_MODULES.keys() - set(source.namelist())):
            write(target, item, (ROOT/'src/trottertracks'/COMMON_MODULES[item]).read_bytes())
        write(target, '__main__.py', (ROOT/'scripts/run_rpe_pbs_storage_worker.py').read_bytes())
        write(target, PREPARATION, (ROOT/'src/trottertracks/rpe_pbs_preparation_batch.py').read_bytes())
    content = result.getvalue()
    sha256 = hashlib.sha256(content).hexdigest()
    directory = Path(output_directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/f'pilot-worker-{sha256[:12]}.pyz'
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError('Existing PBS worker package differs')
    else:
        with path.open('xb') as output:
            output.write(content)
        path.chmod(0o700)
    return {'path': str(path), 'sha256': sha256, 'base_sha256': base_sha256}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--base-sha256', required=True)
    parser.add_argument('--output-directory', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True, help='Fixed PBS interpreter for the executable launcher')
    args = parser.parse_args()
    print(json.dumps(build(args.base, args.base_sha256, args.output_directory, args.python), indent=2))


if __name__ == '__main__':
    main()
