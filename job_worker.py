"""Single local NLP worker."""
import time
import os
from contextlib import contextmanager
from pathlib import Path
from dotenv import load_dotenv
from job_store import JobStore
from bank_retry_policy import pause_metadata

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
STORE = ROOT / 'storage' / 'jobs.sqlite3'


def run_one(store):
    job = store.claim()
    if not job:
        return False
    try:
        if job['kind'] == 'smoke':
            result = {'echo': job['payload']['message']}
        elif job['kind'] == 'extract':
            import adapter
            payload = job['payload']
            folder = store.path.parent
            result = adapter.extract(folder / 'uploads' / (payload['sha256'] + '.pdf'),
                                     payload['material_id'], folder / 'extractions' / job['id'])
        elif job['kind'] == 'generate':
            import adapter
            payload = job['payload']
            source = store.get(payload['extraction_job_id'])
            if not source or source['kind'] != 'extract' or source['status'] != 'completed':
                raise ValueError('Extraction unavailable')
            result = adapter.generate(source['result'], payload['quota'],
                                      store.path.parent / 'generations' / job['id'],
                                      payload['existing_stems'])
        else:
            store.finish(job, error={'code': 'unsupported_job', 'retryable': False})
            return True
        store.finish(job, result=result)
    except Exception as exc:
        import adapter
        from api_errors import classify
        status, code, retryable, message = classify(exc)
        detail = str(exc) if type(exc).__name__ == 'ApiPaused' else message
        print(f"Job {job['id']}: {type(exc).__name__}: {detail}", flush=True)
        error = dict(code=code, retryable=retryable, message=message, http_status=status)
        if code == 'api_paused' and job['kind'] in ('generate', 'extract'):
            error.update(pause_metadata(detail))
        store.finish(job, error=error)
    return True


@contextmanager
def single_worker(path):
    """Hold an OS lock; the operating system releases it when the process exits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)

        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


if __name__ == '__main__':
    # Recovery aman karena worker lama tidak boleh berjalan bersamaan.
    with single_worker(STORE.with_suffix(".worker.lock")):
        store = JobStore(STORE)
        recovered, failed = store.recover_interrupted()
        print(f'ProBisa job worker ready; recovered={recovered}, failed={failed}', flush=True)
        while True:
            if not run_one(store):
                time.sleep(1)
