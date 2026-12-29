import unittest
from unittest.mock import patch
import app as web
from api_errors import ApiPaused, ModelResponseError, BudgetExceededError


class GradeEssayTest(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()
        self.item = {'question': {'stem': 'Jelaskan hubungan A dan B.',
                                 'rubric': [{'criterion': 'Hubungan', 'weight': 100,
                                             'full': 'Lengkap', 'partial': 'Sebagian', 'zero': 'Tidak tepat'}],
                                 'alternative_answers': 'A mendukung B'},
                     'assessed_target_ids': ['t1'],
                     'evidence': {'t1': [{'chunk_id': 'p1', 'quote': 'A mendukung B'}]}}
        self.payload = {'private_item': self.item, 'answer': 'A mendukung B.'}

    def test_success(self):
        result = {'status': 'berhasil', 'status_penilaian': 'final',
                  'total_score': 50, 'max_score': 100, 'normalized_score': .5,
                  'criteria_scores': [{'criterion_id': 'R01', 'score': 50,
                                       'max_score': 100, 'feedback': 'Sebagian'}],
                  'feedback': 'R01 - Sebagian'}
        with patch('adapter.grade', return_value=result) as grade:
            response = self.client.post('/grade-essay', json=self.payload)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json, result)
            grade.assert_called_once_with(self.item, self.payload['answer'])

    def test_invalid_input(self):
        with patch('adapter.grade') as grade:
            for payload in ([], {}, self.payload | {'answer': ''},
                            self.payload | {'answer': 123},
                            self.payload | {'answer': 'x' * 20001},
                            self.payload | {'private_item': {'question': {'options': [], 'rubric': [1]}}}):
                self.assertEqual(self.client.post('/grade-essay', json=payload).status_code, 422)
            grade.assert_not_called()

    def test_errors_are_not_scores(self):
        for error, status, code in ((ApiPaused(), 503, 'api_paused'),
                                    (BudgetExceededError(), 503, 'budget_exceeded'),
                                    (ModelResponseError(), 502, 'model_response_error'),
                                    (ValueError(), 422, 'invalid_input'),
                                    (RuntimeError(), 500, 'internal_error')):
            with self.subTest(code=code), patch('adapter.grade', side_effect=error):
                response = self.client.post('/grade-essay', json=self.payload)
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json['code'], code)
                self.assertNotIn('normalized_score', response.json)
