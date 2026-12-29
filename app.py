"""Local integration bootstrap. Live endpoints are added after contract mapping."""
import os
import shutil
import hashlib
import json
from collections import Counter
from filelock import FileLock
from pathlib import Path
from dotenv import load_dotenv
from flask import Flask, jsonify, request, abort
from uuid import UUID
from job_store import JobStore
from job_worker import STORE


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
import adapter
from api_errors import classify
from werkzeug.exceptions import HTTPException

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

@app.get('/health')
def health():
    keys = ['GEMINI_31_API_KEY', 'GEMINI_35_API_KEY', 'ASTRA_COMPAT_KEY', 'ASTRA_COMPAT_URL']
    return jsonify(status='ok', service='ProBisa NLP', pipeline='imported',
                   java_found=bool(shutil.which('java')),
                   configured={key: bool(os.getenv(key, '').strip()) for key in keys})

@app.errorhandler(Exception)
def handle_error(error):
    if isinstance(error, HTTPException):
        return jsonify(status='gagal', code=error.name.lower().replace(' ', '_'),
                       retryable=False, message=error.description), error.code
    status, code, retryable, message = classify(error)
    app.logger.error('NLP failure: %s', type(error).__name__)
    return jsonify(status='gagal', code=code, retryable=retryable, message=message), status


@app.post('/jobs/smoke')
def smoke():
    data = request.get_json()
    if not isinstance(data, dict) or not isinstance(data.get('request_id'), str) or not isinstance(data.get('message'), str) or len(data['message']) > 200:
        raise ValueError('Invalid smoke input')
    job_id = str(UUID(data['request_id']))
    job = JobStore(STORE).submit(job_id, 'smoke', {'message': data['message']})
    return jsonify(job_id=job['id'], status=job['status']), 202

@app.post('/extract')
def extract_pdf():
    job_id = str(UUID(request.form.get('request_id', '')))
    material_id = request.form.get('material_id', '').strip()
    if not material_id or len(material_id) > 100:
        raise ValueError('Invalid material ID')
    pdf = request.files.get('file')
    if not pdf or not pdf.filename.lower().endswith('.pdf'):
        raise ValueError('PDF required')
    content = pdf.read()
    if not content.startswith(b'%PDF-'):
        raise ValueError('Invalid PDF header')
    digest = hashlib.sha256(content).hexdigest()
    folder = Path(STORE).parent / 'uploads'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (digest + '.pdf')
    with FileLock(str(path) + '.lock'):
        if not path.exists():
            temp = path.with_suffix('.tmp')
            temp.write_bytes(content)
            temp.replace(path)
    job = JobStore(STORE).submit(job_id, 'extract', {
        'material_id': material_id, 'sha256': digest})
    return jsonify(job_id=job['id'], status=job['status']), 202

@app.post('/generate')
def generate_bank():
    data = request.get_json()
    if not isinstance(data, dict):
        raise ValueError('Invalid generation input')
    job_id = str(UUID(str(data.get('request_id', ''))))
    source_id = str(UUID(str(data.get('extraction_job_id', ''))))
    store = JobStore(STORE)
    source = store.get(source_id)
    if not source:
        abort(404)
    if source['kind'] != 'extract' or source['status'] != 'completed':
        abort(409)
    state = source['result'] or {}
    if not state.get('registry') or not state.get('data'):
        raise ValueError('Extraction has no registry')
    quota = data.get('quota')
    history = data.get('existing_stems', [])
    if not isinstance(quota, dict) or not quota or len(quota) > 600:
        raise ValueError('Invalid quota')
    if any(type(n) is not int or n <= 0 for n in quota.values()) or sum(quota.values()) > 1000:
        raise ValueError('Invalid quota count')
    if not isinstance(history, list) or len(history) > 10000 or any(
        not isinstance(x, str) or not x.strip() or len(x) > 20000 for x in history
    ):
        raise ValueError('Invalid history')
    caps = {f"{t['ref_topik']}|{level}": count
            for t in state['topik'] for level, count in t['kapasitas_bloom'].items()}
    if any(k not in caps or n > caps[k] for k, n in quota.items()):
        raise ValueError('Quota exceeds candidate capacity')
    job = store.submit(job_id, 'generate', {
        'extraction_job_id': source_id, 'quota': quota, 'existing_stems': history})
    return jsonify(job_id=job['id'], status=job['status']), 202

@app.post('/grade-essay')
def grade_essay():
    data = request.get_json()
    if not isinstance(data, dict):
        raise ValueError('Invalid grading input')
    item, answer = data.get('private_item'), data.get('answer')
    if not isinstance(item, dict) or not isinstance(item.get('question'), dict):
        raise ValueError('Invalid private item')
    question = item['question']
    if 'options' in question or not isinstance(question.get('rubric'), list) or not question['rubric']:
        raise ValueError('Essay rubric required')
    if not isinstance(answer, str) or not answer.strip() or len(answer) > 20000:
        raise ValueError('Invalid essay answer')
    return jsonify(adapter.grade(item, answer))

@app.post('/review')
def review_report():
    data = request.get_json()
    if not isinstance(data, dict):
        raise ValueError('Invalid review input')
    for key in ('soal_dilaporkan', 'sumber'):
        if not isinstance(data.get(key), dict) or not data[key]:
            raise ValueError('Question and source required')
    for key in ('alasan_laporan', 'kategori'):
        if data.get(key) is not None and not isinstance(data[key], str):
            raise ValueError('Invalid report text')
    if data.get('soal_terkini') is not None and not isinstance(data['soal_terkini'], dict):
        raise ValueError('Invalid current question')
    fields = ('soal_dilaporkan', 'sumber', 'alasan_laporan', 'kategori', 'soal_terkini')
    return jsonify(adapter.review({key: data.get(key) for key in fields}))

@app.post('/jobs/<job_id>/resume')
def resume_job(job_id):
    store = JobStore(STORE)
    if not store.get(job_id):
        abort(404)
    if not store.resume(job_id):
        abort(409)
    return jsonify(job_id=job_id, status='queued'), 202

@app.get('/jobs/<job_id>')
def job_status(job_id):
    job = JobStore(STORE).get(job_id)
    if not job:
        abort(404)
    response = {k: job[k]
        for k in ('id', 'status', 'attempts', 'result', 'error', 'ready')
    }
    if job['kind'] == 'generate':
        folder = Path(STORE).parent / 'generations' / job['id']
        progress = Counter()
        try:
            files = sorted(folder.rglob('bank.json'),key=lambda p: p.stat().st_mtime,reverse=True)
            if files:
                bank = json.loads(files[0].read_text(encoding='utf-8-sig'))
                for item in bank.get('accepted', []):
                    if item.get('ref_topik') and item.get('bloom'):
                        progress[f"{item['ref_topik']}|{item['bloom']}"] += 1
        except (OSError, ValueError):
            pass
        response['progress'] = dict(progress)
    return jsonify(response)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
