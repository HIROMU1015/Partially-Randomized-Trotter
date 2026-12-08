import os
import threading
import time
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from trottertracks import rpe_optimizer_concurrent as C
from trottertracks.rpe_lock_profile import ProfiledRLock, SharedLockProfile


def sites(summary):
    return {row['site'].rsplit(':', 1)[0]: row for row in summary['sites']}


class SharedLockProfileTest(unittest.TestCase):
    def condition(self, **kwargs):
        profile = SharedLockProfile(**kwargs)
        return profile, threading.Condition(ProfiledRLock(profile))

    def test_outermost_hold_is_attributed_to_the_caller_line(self):
        profile, cv = self.condition()
        def holder():
            with cv:
                with cv:  # reentrant: neither a second acquisition nor a second site
                    time.sleep(.05)
        holder()
        summary = profile.drain()
        row = sites(summary)['test_rpe_lock_profile.py:holder']
        self.assertEqual(row['acquisitions'], 1)
        self.assertGreaterEqual(row['held_seconds'], .045)
        self.assertEqual(row['held_seconds'], row['held_max_seconds'])
        self.assertEqual(summary['acquisitions'], 1)
        self.assertFalse(cv._is_owned())
        self.assertIsNone(profile.drain())  # drained statistics are reset

    def test_condition_wait_releases_and_is_not_counted_as_held(self):
        profile, cv = self.condition()
        entered = threading.Event()
        def waiter():
            with cv:
                entered.set()
                cv.wait(2)
        thread = threading.Thread(target=waiter)
        thread.start()
        self.assertTrue(entered.wait(2))
        time.sleep(.1)
        def notifier():
            with cv:  # acquirable while the waiter waits
                cv.notify_all()
        notifier()
        thread.join(2)
        rows = sites(profile.drain())
        self.assertLess(rows['test_rpe_lock_profile.py:waiter']['held_seconds'], .05)
        self.assertEqual(rows['test_rpe_lock_profile.py:notifier']['acquisitions'], 1)

    def test_contention_and_failed_acquisitions_are_reported_by_site(self):
        profile, cv = self.condition()
        holding = threading.Event()
        release = threading.Event()
        def holder():
            with cv:
                holding.set()
                release.wait(2)
        thread = threading.Thread(target=holder)
        thread.start()
        self.assertTrue(holding.wait(2))
        def deferring():
            return cv.acquire(timeout=.05)
        self.assertFalse(deferring())
        threading.Timer(.05, release.set).start()
        def waiting():
            with cv:
                pass
        waiting()
        thread.join(2)
        rows = sites(profile.drain())
        self.assertEqual(rows['test_rpe_lock_profile.py:deferring']['busy'], 1)
        self.assertEqual(rows['test_rpe_lock_profile.py:deferring']['acquisitions'], 0)
        self.assertGreaterEqual(rows['test_rpe_lock_profile.py:deferring']['wait_seconds'], .04)
        self.assertGreaterEqual(rows['test_rpe_lock_profile.py:waiting']['wait_seconds'], .02)
        self.assertEqual(rows['test_rpe_lock_profile.py:holder']['slow_holds'], 0)

    def test_helper_context_managers_are_skipped(self):
        profile, cv = self.condition(helpers=('_queue_lock_helper',))
        @contextmanager
        def _queue_lock_helper():
            cv.acquire()
            try:
                yield
            finally:
                cv.release()
        def endpoint():
            with _queue_lock_helper():
                pass
        endpoint()
        self.assertIn('test_rpe_lock_profile.py:endpoint', sites(profile.drain()))

    def test_release_without_ownership_raises(self):
        _, cv = self.condition()
        with self.assertRaises(RuntimeError):
            cv.release()

    def test_summary_is_bounded_and_ordered(self):
        profile, cv = self.condition(slow_seconds=.01)
        def site_a():
            with cv:
                time.sleep(.02)
        def site_b():
            with cv:
                pass
        site_a()
        for _ in range(3):
            site_b()
        summary = profile.drain(limit=1)
        self.assertEqual(len(summary['sites']), 1)
        self.assertTrue(summary['sites'][0]['site'].startswith('test_rpe_lock_profile.py:site_a:'))
        self.assertEqual(summary['sites'][0]['slow_holds'], 1)
        self.assertEqual(summary['other_sites']['count'], 1)
        self.assertEqual(summary['acquisitions'], 4)


class RevisionConditionProfileTest(unittest.TestCase):
    def test_revision_condition_profiles_by_default_and_can_be_disabled(self):
        cv = C.RevisionCondition()
        self.assertIsInstance(cv._lock, ProfiledRLock)
        with cv:
            cv.notify()
        self.assertEqual(cv.revision, 1)
        self.assertEqual(cv.lock_profile.drain()['acquisitions'], 1)
        with patch.dict(os.environ, {'RPE_SHARED_LOCK_PROFILE': '0'}):
            plain = C.RevisionCondition()
        self.assertIsNone(plain.lock_profile)
        self.assertNotIsInstance(plain._lock, ProfiledRLock)

    def test_monitor_report_logs_a_drained_summary(self):
        cv = C.RevisionCondition()
        with cv:
            pass
        events = []
        executor = type('Fixture', (), {})()
        executor.state = type('State', (), {'cv': cv})()
        executor.log = lambda **event: events.append(event)
        C.ConcurrentExecutor._report_shared_lock_profile(executor)
        C.ConcurrentExecutor._report_shared_lock_profile(executor)  # nothing new: no event
        self.assertEqual([event['event'] for event in events], ['SHARED_LOCK_PROFILE'])
        self.assertEqual(events[0]['acquisitions'], 1)


if __name__ == '__main__':
    unittest.main()
