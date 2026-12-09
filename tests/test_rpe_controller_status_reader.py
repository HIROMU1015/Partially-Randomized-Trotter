import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import show_rpe_controller_status as reader  # noqa: E402


def status(hostname, **selector):
    return dict(
        schema='rpe-controller-status-v1', sequence=3,
        written=dict(UTC='2026-12-09T02:00:00Z', epoch=1.0),
        controller=dict(hostname=hostname, pid=7, run_dir='/fixture/part',
                        environment=dict(RPE_PBS_INDEPENDENT_PREPARATION='1')),
        selectors=dict(PR_DF=dict(dict(phase='AWAITING_INPUTS', phase_age_seconds=600., standby_remaining=3611,
                                       awaiting_dry_checks=False, queued_speculative=0, queued_demand=0,
                                       last_refill_age_seconds=590., last_refill_added=8, refilled_total=40,
                                       small_point_wait=dict(blocking_M=12, blocking_grid_k=-12, reason='INPUT_WAITING',
                                                             blockers_at_point=1, blocking_configuration='c' * 20),
                                       small_point_wait_age_seconds=610.), **selector)),
        queue=dict(observed_age_seconds=1., active=2, capacity=96, queued_task_reasons={},
                   active_jobs={'PREPARATION:signal': {'RUNNING': 1}},
                   hosts={'local': dict(idle_reason='PREPARATION_WAIT', owned=2, fresh_free_slots=0)},
                   longest_running_preparations=[dict(job_id='p' * 20, stage='signal', state='RUNNING',
                                                      host='local', running_seconds=1800.)]),
        hosts={'local': dict(offer=dict(stage='PBS_LIVE_HEADROOM', slots=0),
                             live_headroom=dict(wait='NO_READY_DEMAND', available_cpu=92, observed_cpu_cores=96))})


class ControllerStatusReader(unittest.TestCase):
    def run_reader(self, text):
        output = io.StringIO()
        with patch.object(sys, 'stdin', io.StringIO(text)), contextlib.redirect_stdout(output):
            code = reader.main(['-'])
        return code, output.getvalue()

    def test_concatenated_documents_and_stalled_standby_warning(self):
        text = json.dumps(status('node-a')) + '\n' + json.dumps(status('node-b', last_refill_age_seconds=5.))
        code, output = self.run_reader(text)
        self.assertEqual(code, 0)
        self.assertIn('node-a pid=7', output)
        self.assertIn('node-b pid=7', output)
        self.assertEqual(output.count('WARNING standby is not being reserved'), 1)
        self.assertIn('M=12 k=-12 INPUT_WAITING', output)
        self.assertIn('preparation signal', output)
        self.assertIn('idle_reason=PREPARATION_WAIT', output)

    def test_awaiting_dry_checks_is_not_a_stall(self):
        _, output = self.run_reader(json.dumps(status('node-a', awaiting_dry_checks=True)))
        self.assertNotIn('WARNING', output)

    def test_empty_input_fails(self):
        code, _ = self.run_reader('')
        self.assertEqual(code, 1)


if __name__ == '__main__':
    unittest.main()
