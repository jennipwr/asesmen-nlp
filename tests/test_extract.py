import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import app as web
from job_store import JobStore
from job_worker import run_one
from api_errors import ApiPaused


class ExtractTest(unittest.TestCase):
    def test_upload_worker_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / 'jobs.db'
            with patch.object(web, 'STORE', db), web.app.test_client() as client:
                job_id = str(uuid4())
                def submit(content):
                    return client.post('/extract', data={
                        'request_id': job_id, 'material_id': 'test',
                        'file': (io.BytesIO(content), 'materi.pdf')})
                self.assertEqual(submit(b'bad').status_code, 422)
                self.assertEqual(submit(b'%PDF-test').status_code, 202)
                self.assertEqual(submit(b'%PDF-test').status_code, 202)
                self.assertEqual(submit(b'%PDF-other').status_code, 422)
                store = JobStore(db)
                with patch('adapter.extract', side_effect=ApiPaused()):
                    self.assertTrue(run_one(store))
                self.assertEqual(store.get(job_id)['status'], 'paused')
                self.assertEqual(client.post(f'/jobs/{job_id}/resume').status_code, 202)
                result = {'material_id': 'test', 'topik': [], 'registry': None}
                with patch('adapter.extract', return_value=result) as extract:
                    self.assertTrue(run_one(store))
                    self.assertTrue(extract.call_args.args[0].is_file())
                self.assertEqual(client.get(f'/jobs/{job_id}').json['result'], result)
                self.assertFalse(run_one(store))
