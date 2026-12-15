"""Run the frozen preparation worker with a private writable cache."""
import json
import sys
from pathlib import Path


def main(work, config, adapter=None):
    run = json.loads(config.read_bytes())
    sys.path.insert(0, str(Path(run['preparation_root'])/'src'))
    from trottertracks.rpe_preparation_worker import execute, digest
    req = json.loads((work/'REQUEST.json').read_bytes())
    profile = dict(run['preparation_profile'], work_dir=str(work),
                   artifact_cache_directory=str(work/'cache'),
                   prior_artifact_cache_directories=[str(work/'input-cas')])
    stage = req['preparation']['stage']
    if adapter and stage in ('compile','determination') and run['molecule'] == 'H4':
        for item in profile['preparation_profiles']:
            if item['stage'] == stage:
                item['profile'].update(adapter)
    assignment = dict(job_id=req['request_id'], request=req, request_sha256=digest(req),
                      source_manifest=req['preparation']['source'])
    execute(assignment, profile, work)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3]) if len(sys.argv) > 3 else None)
