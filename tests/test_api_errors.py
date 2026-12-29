import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adapter
from api_errors import classify, ModelResponseError, ApiPaused, BudgetExceededError


class ErrorContractTest(unittest.TestCase):
    def test_mapping(self):
        for error, expected in [(ValueError(), (422, 'invalid_input', False)),
                                (ModelResponseError(), (502, 'model_response_error', True)),
                                (ApiPaused(), (503, 'api_paused', True)),
                                (BudgetExceededError(), (503, 'budget_exceeded', True)),
                                (RuntimeError(), (500, 'internal_error', False))]:
            with self.subTest(error=type(error).__name__):
                self.assertEqual(classify(error)[:3], expected)

    def test_health_and_missing_route(self):
        from app import app
        with app.test_client() as client:
            self.assertEqual(client.get('/health').json['status'], 'ok')
            self.assertEqual(client.get('/missing').status_code, 404)
