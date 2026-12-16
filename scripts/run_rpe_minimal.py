"""Versioned node entry. Invoked by rpe_minimal_keeper.py on the allocated node."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from trottertracks.rpe_minimal_store import owner, read
from trottertracks.rpe_minimal_worker import Worker
from trottertracks.rpe_minimal_planner import Planner
from trottertracks.rpe_minimal_selector import IncrementalSearch


def main(role, control, node, root, version):
    root, control, version = Path(root), Path(control), int(version)
    worker = role == 'worker'
    with owner(root/'nodes'/node if worker else root/'plan'):
        held = read(control).get('held_compile', {})
        service = (Worker(root, node, version, held_compile=held) if worker else
                   Planner(root, selector=IncrementalSearch(), held_compile=held))
        while True:
            try:
                cfg = read(control)
                if worker:
                    result = service.tick(cfg)
                    if result is not None:
                        return result
                else:
                    if (cfg['run'] != str(root) or cfg['state'] == 'stopped'
                            or cfg['version'] != version or cfg.get('planner') != node):
                        return 0
                    if cfg.get('h68_stage1') and service.run['molecule'] in ('H6','H8'):
                        service.run['h68_stage1'] = cfg['h68_stage1']
                        service.run['monitor_version'] = version
                        service.run['h68_hold'] = cfg.get('h68_hold', False)
                        service.run['held_compile'] = cfg.get('held_compile', {})
                        if cfg.get('precision'):
                            service.run['precision'] = cfg['precision']
                    if cfg.get('samer_price') and service.run['molecule'] == 'H4':
                        service.run['samer_price'] = cfg['samer_price']
                        if cfg.get('precision'):
                            service.run['precision'] = cfg['precision']
                        if cfg.get('leader_price'):
                            service.run['leader_price'] = cfg['leader_price']
                    service.tick(paused=cfg['state'] == 'paused')
            except OSError as exc:
                print(exc, file=sys.stderr, flush=True)
            time.sleep(.25 if worker else 1)


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
