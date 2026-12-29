import unittest
from bank_retry_policy import pause_metadata


class RetryPolicyTest(unittest.TestCase):
    def test_temporary(self):
        self.assertEqual(pause_metadata('Gateway belum tersedia. Ulangi setelah 300 detik.'),
                         {'auto_retry': True, 'retry_after': 300})
        self.assertTrue(pause_metadata('Gateway timeout.')['auto_retry'])
        self.assertTrue(pause_metadata('Jeda server masih 240 detik.')['auto_retry'])

    def test_permanent(self):
        for message in ['Gateway HTTP 401. Cek izin, kuota, model dan URL. Tidak diulang.',
                        'Gemini 429. Kuota harian tidak tersedia.', 'ASTRA_RPM salah',
                        'Gateway length. Respons terpotong']:
            self.assertFalse(pause_metadata(message)['auto_retry'])


if __name__ == '__main__':
    unittest.main()
