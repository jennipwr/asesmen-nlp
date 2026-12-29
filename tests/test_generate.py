import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
import app as web
from job_store import JobStore
from job_worker import run_one
from api_errors import ApiPaused


class GenerateTest(unittest.TestCase):
    def test_generation(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / 'jobs.db'
            store = JobStore(db)
            source_id = str(uuid4())
            state = {'registry': {'targets': [1]}, 'data': {'chunks': [1]},
                     'topik': [{'ref_topik': 'T-test', 'kapasitas_bloom': {'C1': 2, 'C6': 0}}]}
            store.submit(source_id, 'extract', {})
            store.finish(store.claim(), result=state)
            job_id = str(uuid4())
            payload = {'request_id': job_id, 'extraction_job_id': source_id,
                       'quota': {'T-test|C1': 2}, 'existing_stems': ['Old question']}
            with patch.object(web, 'STORE', db), web.app.test_client() as client:
                def post(**changes):
                    return client.post('/generate', json=payload | changes)
                self.assertEqual(post(extraction_job_id=str(uuid4())).status_code, 404)
                for quota in ({'T-test|C6': 1}, {'T-test|C1': 3}, {'T-test|C1': True}, {}):
                    self.assertEqual(post(quota=quota).status_code, 422)
                self.assertEqual(post().status_code, 202)
                self.assertEqual(post().status_code, 202)
                self.assertEqual(post(quota={'T-test|C1': 1}).status_code, 422)
                with patch('adapter.generate', side_effect=ApiPaused()):
                    self.assertTrue(run_one(store))
                self.assertEqual(store.get(job_id)['status'], 'paused')
                self.assertEqual(client.post(f'/jobs/{job_id}/resume').status_code, 202)
                result = {'private_items': [{'question_id': 'q1'}], 'shortfall': 1}
                with patch('adapter.generate', return_value=result) as generate:
                    self.assertTrue(run_one(store))
                    generate.assert_called_once_with(state, payload['quota'],
                        db.parent / 'generations' / job_id, payload['existing_stems'])
                self.assertEqual(client.get(f'/jobs/{job_id}').json['result'], result)
                self.assertFalse(run_one(store))
