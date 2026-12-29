"""Persistent local queue. One worker; interrupted jobs require explicit recovery."""
import json
import sqlite3
import time
from pathlib import Path
from contextlib import closing

class JobStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute('''CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL,
                status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                ready REAL NOT NULL, result TEXT, error TEXT)''')

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def submit(self, job_id, kind, payload):
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with closing(self.connect()) as db, db:
            db.execute('INSERT OR IGNORE INTO jobs(id,kind,payload,status,ready) VALUES(?,?,?,\'queued\',?)', (job_id,kind,raw,time.time()))
            row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
            if row['kind'] != kind or row['payload'] != raw:
                raise ValueError('Request ID already used for different input')
        return self.get(job_id)

    def get(self, job_id):
        with closing(self.connect()) as db:
            row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        for key in ('payload','result','error'):
            result[key] = json.loads(result[key]) if result[key] is not None else None
        return result

    def claim(self):
        with closing(self.connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT id FROM jobs WHERE status='queued' AND ready<=? ORDER BY ready,id LIMIT 1", (time.time(),)).fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET status='processing', attempts=attempts+1 WHERE id=?", (row['id'],))
        return self.get(row['id'])

    def finish(self, job, result=None, error=None):
        status, delay = 'completed', 0
        if error:
            code = error['code']
            if code in ('api_paused','budget_exceeded'):
                status = 'paused'
            elif code == 'model_response_error' and job['attempts'] < 2:
                status, delay = 'queued', 15
            else:
                status = 'failed'
        with closing(self.connect()) as db, db:
            db.execute("UPDATE jobs SET status=?,ready=?,result=?,error=? WHERE id=? AND status='processing' AND attempts=?", (status,time.time()+delay,json.dumps(result),json.dumps(error),job['id'],job['attempts']))

    def recover_interrupted(self, max_attempts=3):
        """Only call after acquiring the exclusive worker lock."""
        with closing(self.connect()) as db, db:
            recovered = db.execute(
                "UPDATE jobs SET status='queued', ready=?, error=NULL "
                "WHERE status='processing' AND attempts<?",
                (time.time(), max_attempts),
            ).rowcount
            failed = db.execute(
                "UPDATE jobs SET status='failed', error=? "
                "WHERE status='processing' AND attempts>=?",
                (json.dumps({"code": "worker_interrupted", "retryable": False,
                             "message": "Worker terhenti berulang kali."}), max_attempts),
            ).rowcount
        return recovered, failed

    def resume(self, job_id):
        with closing(self.connect()) as db, db:
            return db.execute("UPDATE jobs SET status='queued',ready=?,error=NULL WHERE id=? AND status='paused'", (time.time(),job_id)).rowcount == 1
