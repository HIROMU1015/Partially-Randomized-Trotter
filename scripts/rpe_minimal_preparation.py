"""Run the frozen preparation worker with a private writable cache."""
import json
import sys
from pathlib import Path


def include_mapper(profile, spec):
    """H6 adaptive signals use the mapper already fixed by this RUN's compile profile."""
    name = 'src/trottertracks/rpe_hchain_mapper.py'
    expected = spec.get('required_adapter_files',{}).get(name)
    if not expected:
        return
    stages = {item['stage']:item['profile'] for item in profile['preparation_profiles']}
    signal, compile_profile = stages['signal'], stages['compile']
    dst, src = (p['preparation_adapter_manifest'] for p in (signal,compile_profile))
    if (signal['preparation_adapter_root'] == compile_profile['preparation_adapter_root']
            and dst['commit'] == src['commit'] and src['files'].get(name) == expected):
        dst['files'].setdefault(name,expected)


def precision_profile(run, profile, adapter):
    # The H6/H8 RUNs predate the determination queue. Reuse the same
    # frozen provider, assets and Q3 view, with one thread for V2.
    rules = profile['preparation_profiles']
    base = next(item['profile'] for item in rules if item['stage'] == 'signal')
    selected = dict(base, **adapter)
    selected.update(task_cpu_count=adapter.get('task_cpu_count', 1), preparation_sources={**base['preparation_sources'], **run['views']})
    rules.append(dict(stage='determination', provider='HCHAIN_DETERMINATION', profile=selected))


def main(work, config, adapter=None):
    run = json.loads(config.read_bytes())
    req = json.loads((work/'REQUEST.json').read_bytes())
    stage = req['preparation']['stage']
    precision = adapter and stage == 'determination' and run['molecule'] in ('H6','H8')
    # The installed H6/H8 preparation runner only knows signal, compile
    # and audit. Use this release's determination runner for V2 alone.
    transport = Path(__file__).resolve().parents[1] if precision else Path(run['preparation_root'])
    sys.path.insert(0, str(transport/'src'))
    from trottertracks.rpe_preparation_worker import execute, digest
    profile = dict(run['preparation_profile'], work_dir=str(work),
                   artifact_cache_directory=str(work/'cache'),
                   prior_artifact_cache_directories=[str(work/'input-cas')])
    if precision:
        precision_profile(run, profile, adapter)
    if stage == 'signal' and run['molecule'] == 'H6':
        include_mapper(profile, req['preparation'])
    if adapter and ((stage in ('compile','determination') and run['molecule'] == 'H4')
                    or (stage == 'compile' and run['molecule'] in ('H6','H8'))):
        for item in profile['preparation_profiles']:
            if item['stage'] == stage:
                item['profile'].update(adapter)
    assignment = dict(job_id=req['request_id'], request=req, request_sha256=digest(req),
                      source_manifest=req['preparation']['source'])
    execute(assignment, profile, work)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3]) if len(sys.argv) > 3 else None)
