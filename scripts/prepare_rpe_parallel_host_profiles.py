"""Generate inactive per-molecule worker profiles from a fixed non-PBS round.

No connections, scientific execution, installation or release activation.
Remote profile documents must be placed at their declared path before Start.
"""
import argparse
import json
from pathlib import Path, PurePosixPath
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from trottertracks.rpe_run_hosts import isolated_profile, non_pbs_hosts


def prepare(round_document, system, output):
    # Operate on the caller's newly loaded round, never on an existing run.
    distributed = round_document['executor']['distributed']
    if distributed.get('pbs'):
        raise ValueError('Use a non-PBS candidate round for molecular host partitions')
    profiles = distributed.get('preparation_profiles') or {}
    local = distributed.get('local_worker') or {}
    hosts = non_pbs_hosts(distributed)
    remote = {w['host_id']:w for w in (distributed.get('relay') or {}).get('workers', ())}
    selected = {}
    for host in hosts:
        profile = local if host == local.get('host_id') else profiles.get(host)
        if not profile or profile.get('host_id') != host or not profile.get('work_dir'):
            raise ValueError('Missing worker profile for '+host)
        selected[host] = isolated_profile(profile, system)
    output.mkdir(parents=True, exist_ok=False)
    def write(name, value):
        path = output/name
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
        return str(path)
    placements = {}
    for host, profile in selected.items():
        file = write(host+'.PROFILE.json', profile)
        profiles[host] = profile
        if host == local.get('host_id'):
            distributed['local_worker'] = profile
        else:
            declaration = remote[host]
            before = PurePosixPath(declaration['profile'])
            after = before.with_name(before.stem+'.parallel-'+system+before.suffix)
            declaration['profile'] = str(after)
            placements[host] = dict(candidate_file=file, destination=str(after), base_profile=str(before))
    distributed['preparation_profiles'] = profiles
    if distributed.get('port', 0) != 0:
        # The initial independent controller binds its own unused loopback port.
        distributed['port'] = 0
    write('ROUND.json', round_document)
    write('PROFILE_PLACEMENTS.json', placements)
    return placements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round-file', required=True, type=Path)
    parser.add_argument('--system', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    prepare(json.loads(args.round_file.read_text()),args.system,args.output)


if __name__ == '__main__': main()
