"""Shared HTTP error contract; no automatic model calls or retries."""
from llm import ModelResponseError
from api_pacing import ApiPaused
from budget import BudgetExceededError


def classify(error):
    if isinstance(error, ModelResponseError):
        return 502, 'model_response_error', True, 'Respons model tidak valid.'
    if isinstance(error, ApiPaused):
        return 503, 'api_paused', True, 'Layanan model sedang ditunda.'
    if isinstance(error, BudgetExceededError):
        return 503, 'budget_exceeded', True, 'Anggaran panggilan sesi tercapai.'
    if isinstance(error, ValueError):
        return 422, 'invalid_input', False, 'Input NLP tidak valid.'
    return 500, 'internal_error', False, 'Kesalahan internal NLP.'
