import tempfile
import unittest
from pathlib import Path
from contextlib import closing
from job_store import JobStore
from job_worker import run_one


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = JobStore(Path(self.tmp.name) / 'jobs.db')

    def test_duplicate_and_result(self):
        s = self.store
        s.submit('a', 'smoke', {'message': 'ok'})
        s.submit('a', 'smoke', {'message': 'ok'})
        self.assertTrue(run_one(s))
        self.assertFalse(run_one(s))
        self.assertEqual(s.get('a')['result'], {'echo': 'ok'})
        self.assertEqual(s.get('a')['attempts'], 1)

        with self.assertRaises(ValueError):
            s.submit('a', 'smoke', {'message': 'different'})

    def test_pause(self):
        s = self.store
        s.submit('a', 'smoke', {'message': 'ok'})
        s.finish(s.claim(), error={'code': 'budget_exceeded'})
        self.assertEqual(s.get('a')['status'], 'paused')
        self.assertIsNone(s.claim())
        self.assertTrue(s.resume('a'))
        self.assertTrue(run_one(s))

    def test_retry_limit(self):
        s = self.store
        s.submit('a', 'smoke', {'message': 'ok'})
        s.finish(s.claim(), error={'code': 'model_response_error'})
        self.assertEqual(s.get('a')['status'], 'queued')
        self.assertIsNone(s.claim())

        with closing(s.connect()) as db, db:
            db.execute('UPDATE jobs SET ready=0')

        s.finish(s.claim(), error={'code': 'model_response_error'})
        self.assertEqual(s.get('a')['status'], 'failed')
        self.assertIsNone(s.claim())
    def test_recover_interrupted_job(self):
        s = self.store
        s.submit('a', 'smoke', {'message': 'ok'})
        first = s.claim()
        self.assertEqual(first['status'], 'processing')
        self.assertEqual(s.recover_interrupted(), (1, 0))
        self.assertTrue(run_one(s))
        self.assertEqual(s.get('a')['status'], 'completed')
        self.assertEqual(s.get('a')['attempts'], 2)

    def test_recovery_has_limit(self):
        s = self.store
        s.submit('a', 'smoke', {'message': 'ok'})
        for _ in range(2):
            s.claim()
            self.assertEqual(s.recover_interrupted(), (1, 0))
        s.claim()
        self.assertEqual(s.recover_interrupted(), (0, 1))
        self.assertEqual(s.get('a')['status'], 'failed')
