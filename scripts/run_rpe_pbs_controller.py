#!/usr/bin/env python3
"""Run the complete common optimizer against an existing fixed PBS checkout."""
import json
import os
import runpy
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def main():
    fixed, source, entry, *args = sys.argv[1:]
    if entry not in ('run_rpe_schedule_search.py', 'run_rpe_method_optimizer.py'):
        raise ValueError('Unknown PBS controller entry')
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() != source:
        raise ValueError('Common PBS controller deployment differs')
    sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
    independent_pbs = (os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1'
                       and os.environ.get('RPE_PBS_Q3_ALLOCATION_DIR') and os.environ.get('PBS_JOBID'))
    if independent_pbs:
        from trottertracks.rpe_pbs_offline import input_environment

        # A keeper can outlive several controller versions. Its cached
        # environment may still name the preceding release's object store.
        git_alternates = 'GIT_ALTERNATE_OBJECT_DIRECTORIES'
        os.environ[git_alternates] = input_environment([str(ROOT)])[git_alternates]
    from trottertracks import rpe_controller_context as context
    context.bind(fixed, source)
    path = ROOT/'scripts'/entry
    sys.argv = [str(path), *args]
    if args in (['--check-imports'], ['--check-imports', '--check-q3-storage-profile']):
        # The ordinary entry imports the optimizer; the rest are loaded
        # lazily during preparation, selection and dispatch.
        import importlib
        entry_module = runpy.run_path(str(path))
        modules = [entry_module['O']]
        for name in ('rpe_optimizer_concurrent', 'rpe_q3_worker', 'rpe_scaled_shots',
                     'rpe_scaled_shots_h4', 'rpe_df_closure_screening', 'rpe_q3_evaluation', 'rpe_q3_recovery',
                     'pr_candidate_completion', 'rpe_readiness_io', 'rpe_selector_replay_index',
                     'rpe_selector_checkpoint'):
            modules.append(importlib.import_module('trottertracks.'+name))
        if entry == 'run_rpe_schedule_search.py':
            modules.extend((entry_module['K'], entry_module['K'].CLI))
            if any(m.ROOT != context.fixed_root for m in modules[-2:]):
                raise ValueError('Common PBS schedule helper evidence root differs')
        else:
            modules.append(importlib.import_module('run_rpe_hchain_round'))
        if (entry_module['ROOT'] != context.fixed_root
                or any(not Path(m.__file__).resolve().is_relative_to(ROOT) for m in modules)):
            raise ValueError('Common PBS controller imports differ from selected release')
        from trottertracks import pr_candidate_completion, rpe_pbs_attempt_control
        if pr_candidate_completion.ROOT != context.fixed_root:
            raise ValueError('Common PBS preparation evidence root differs')
        if '--check-q3-storage-profile' in args:
            from trottertracks.rpe_pbs_offline import verify_q3_storage_adapter

            verify_q3_storage_adapter(**json.load(sys.stdin))
        from trottertracks.rpe_pbs_ledger import LEDGER_PROTOCOL
        print(json.dumps(dict(status='PASS', source=source, fixed_root=str(context.fixed_root),
                              local_ledger_protocol=LEDGER_PROTOCOL,
                              entry=entry, imports=[m.__name__ for m in modules],
                              controller_rollover_protocol=rpe_pbs_attempt_control.CONTROLLER_ROLLOVER_PROTOCOL)))
        return
    if entry == 'run_rpe_schedule_search.py' and independent_pbs:
        # Use the H-chain worker's shared admission in the fixed PBS width entry.
        from trottertracks.rpe_local_audit_pilot import UNIFIED_ENV
        os.environ.setdefault(UNIFIED_ENV, '1')
    from trottertracks import rpe_pbs_attempt_control as attempt_control
    from trottertracks.rpe_q3_store import QueueConnectionBusy
    try:
        runpy.run_path(str(path), run_name='__main__')
    except Exception as error:
        cause = error
        while cause is not None and not isinstance(cause, QueueConnectionBusy):
            cause = cause.__cause__
        if cause is not None and attempt_control.controller_rollover_requested(
                attempt_control.controller_rollover_part()):
            traceback.print_exc()
            raise SystemExit(attempt_control.CONTROLLER_QUEUE_BUSY_EXIT) from None
        raise


if __name__ == '__main__':
    main()
