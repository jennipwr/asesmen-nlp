"""Boundary to Marco's unchanged Python modules."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'pipeline'))
import service


def extract(path, material_id, folder):
    return service.ingest_material(str(path), material_id,
        os.environ['PROBISA_EXTRACT_MODEL'], folder, auto_approve=True,
        max_calls=int(os.getenv('PROBISA_EXTRACT_MAX_CALLS', '60')))


def generate(state, quota, folder, history):
    return service.generate_stock(state['registry'], state['data'], quota, folder,
        os.environ['ASTRA_GENERATOR_MODEL'],
        mode='tambahan' if history else 'awal', existing_stems=history,
        max_calls=int(os.getenv('PROBISA_GENERATE_MAX_CALLS', '60')))


def grade(item, answer):
    return service.score_essay(item, answer, os.environ['ASTRA_GRADING_MODEL'])


def review(payload):
    return service.review_report(payload, os.environ['ASTRA_REVIEW_MODEL'])
