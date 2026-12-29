import unittest
from unittest.mock import patch
import app as web
from api_errors import ApiPaused, ModelResponseError, BudgetExceededError


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()
        self.payload = {'soal_dilaporkan': {'pertanyaan_snapshot': 'Apa fungsi A?'},
                        'sumber': {'isi_teks': 'A mendukung B.'},
                        'alasan_laporan': 'Ambigu', 'kategori': 'lainnya',
                        'soal_terkini': {'versi': 1}}

    def test_recommendations(self):
        for action in ('keep', 'disable', 'revise', 'needs_review'):
            result = {'status': 'berhasil', 'model_ai': 'mock',
                      'hasil_pemeriksaan': 'Hasil audit', 'rekomendasi_ai': action,
                      'confidence_ai': .9, 'usulan_revisi': {'catatan': '' if action == 'keep' else 'Periksa premis'}}
            with self.subTest(action=action), patch('adapter.review', return_value=result) as review:
                response = self.client.post('/review', json=self.payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json, result)
                review.assert_called_once_with(self.payload)

    def test_essay_payload(self):
        payload = self.payload | {'soal_dilaporkan': {'tipe_soal_snapshot': 'uraian', 'rubrik_snapshot': [{'weight': 100}]}}
        with patch('adapter.review', return_value={'status': 'berhasil'}) as review:
            self.assertEqual(self.client.post('/review', json=payload).status_code, 200)
            review.assert_called_once_with(payload)

    def test_invalid_input(self):
        with patch('adapter.review') as review:
            for payload in ([], {}, self.payload | {'sumber': None}, self.payload | {'soal_dilaporkan': []},
                            self.payload | {'kategori': 1}, self.payload | {'soal_terkini': 'invalid'}):
                self.assertEqual(self.client.post('/review', json=payload).status_code, 422)
            review.assert_not_called()

    def test_errors(self):
        for error, status, code in ((ApiPaused(), 503, 'api_paused'),
                                    (BudgetExceededError(), 503, 'budget_exceeded'),
                                    (ModelResponseError(), 502, 'model_response_error'),
                                    (ValueError(), 422, 'invalid_input'),
                                    (RuntimeError(), 500, 'internal_error')):
            with self.subTest(code=code), patch('adapter.review', side_effect=error):
                response = self.client.post('/review', json=self.payload)
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json['code'], code)
                self.assertNotIn('rekomendasi_ai', response.json)
