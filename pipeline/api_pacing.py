"""Pengaturan jarak antarpermintaan untuk proses yang memakai storage yang sama."""

import math
import os
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from contextvars import ContextVar
from datetime import timezone
from email.utils import parsedate_to_datetime


class ApiPaused(RuntimeError):
    """Hentikan pekerjaan tanpa memasukkan soal ke kelompok rejected."""


def rpm():
    try:
        n = int(os.environ.get("ASTRA_RPM", "12"))
        if n <= 0:
            raise ValueError()
        return n
    except ValueError:
        raise ApiPaused("ASTRA_RPM harus bilangan bulat positif.") from None


def reserve(folder, model, delay=None):
    """Reservasi dilakukan sesaat sebelum pengiriman. Tidur di luar transaksi."""
    folder.mkdir(parents=True, exist_ok=True)
    period = 60 / rpm() + 0.05
    key = model.strip().removeprefix("models/")
    while True:
        try:
            with closing(sqlite3.connect(folder / "api_pacing.sqlite", timeout=15)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS schedule (model TEXT PRIMARY KEY, ready REAL)")
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT ready FROM schedule WHERE model=?", (key,)).fetchone()
                now = time.time()
                ready = row[0] if row else now
                if delay is not None or ready <= now:
                    due = max(ready, now + delay) if delay is not None else now + period
                    db.execute("INSERT OR REPLACE INTO schedule VALUES (?,?)", (key, due))
                    return
                wait = ready - now
        except sqlite3.Error as exc:
            raise ApiPaused(
                "Jadwal API tidak bisa disimpan. Periksa akses tulis storage dan proses lain."
            ) from exc
        if wait > 180:
            raise ApiPaused(
                f"Jeda server masih {math.ceil(wait)} detik. Lanjutkan nanti dengan perintah yang sama."
            )
        if wait >= 8:
            print(f"Menunggu {math.ceil(wait)} detik sebelum panggilan API berikutnya.", flush=True)
        time.sleep(wait)


def get_status(exc):
    response = getattr(exc, "response", None)
    for code in (
        getattr(exc, "code", None),
        getattr(exc, "status_code", None),
        getattr(response, "status_code", None),
    ):
        if str(code).isdigit():
            return int(code)
    match = re.search(r"\b(429|408|500|502|503|504)\b", str(exc))
    return int(match.group()) if match else None


def retry_after(exc):
    """Ambil saran terlama dari Retry-After, RetryInfo dan pesan desimal."""
    headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
    value = headers.get("Retry-After", headers.get("retry-after", ""))
    seconds = []
    if value:
        try:
            seconds.append(float(value))
        except (TypeError, ValueError):
            try:
                when = parsedate_to_datetime(value)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                seconds.append(when.timestamp() - time.time())
            except (ValueError, TypeError, OverflowError):
                pass
    text = f"{exc} {getattr(exc, 'details', '')} {getattr(exc, 'response_json', '')}"
    for number, unit in re.findall(
        r"(?:retry in\s+|retry_?delay[\"'\s:=]+)(\d+(?:\.\d+)?)\s*(ms|s)", text, re.I
    ):
        seconds.append(float(number) / (1000 if unit.lower() == "ms" else 1))
    return max((v for v in seconds if math.isfinite(v) and v >= 0), default=None)


def recovery(exc, retry):
    """Kembalikan kode dan jeda. Kuota harian atau permintaan invalid tidak diulang."""
    code = get_status(exc)
    text = f"{exc} {getattr(exc, 'details', '')} {getattr(exc, 'response_json', '')}".lower()
    hint = retry_after(exc)
    if code == 429:
        if re.search(
            r"per[ _-]?day|daily|\brpd\b|\btpd\b|(?:limit|quotavalue)[\"' :=]+0\b|insufficient[_ ]credits",
            text,
        ):
            raise ApiPaused(
                "Gemini 429. Kuota harian, kredit atau alokasi model tidak tersedia. Cek AI Studio sebelum melanjutkan."
            )
        minute = any(x in text for x in ("per minute", "perminute", "per_minute", "rpm", "tpm"))
        if not minute and hint is None:
            raise ApiPaused("Gemini 429 tanpa waktu pemulihan. Periksa kuota model di AI Studio.")
        delay = math.ceil(hint) + 1 if hint is not None else 61
        return code, max(delay, 5 * (2**retry))
    if code in (408, 500, 502, 503, 504) or (
        code is None
        and (
            isinstance(exc, (TimeoutError, ConnectionError))
            or type(exc).__name__
            in ("ReadTimeout", "ConnectTimeout", "ConnectError", "RemoteProtocolError", "ReadError")
        )
    ):
        return code or "koneksi", max(3 * (2**retry), math.ceil(hint or 0) + 1)
    if code in (401, 403):
        raise ApiPaused(f"Gemini {code}. Periksa kunci API dan izin proyek.")
    if code == 404:
        raise ApiPaused("Gemini 404. Periksa ketersediaan nama model pada proyek.")
    if code == 400:
        raise ApiPaused("Gemini 400. Periksa parameter permintaan, skema dan akses API. Tidak diulang.")
    raise ApiPaused(
        f"Gemini gagal ({type(exc).__name__}, kode {code or 'tidak tersedia'}). Permintaan tidak diulang."
    )


# Pisahkan gangguan jaringan dari metrik penerimaan soal dan pemakaian token.

_observer = ContextVar("astra_api_observer", default=None)


@contextmanager
def observe(callback):
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def report(model, status, retry, delay=None, tokens=None):
    callback = _observer.get()
    if callback is not None:
        callback(dict(model=model, status=status, attempt=retry + 1, delay_s=delay, tokens=tokens))
