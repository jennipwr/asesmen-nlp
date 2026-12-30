"""Classify existing ApiPaused messages without changing generation or prompts."""
import re


def pause_metadata(detail):
    text = detail.lower()

    temporary = (
        'gateway timeout',
        'gateway belum tersedia',
        'jeda server masih',
        'gemini 503',
        'gemini 504',
        'gemini koneksi',
    )

    permanent = (
        'kuota harian',
        'insufficient',
        'kunci api',
        'cek izin',
        'periksa kuota',
        'tidak diulang',
        'tidak tersedia. cek',
    )

    allowed = any(item in text for item in temporary) and not any(
        item in text for item in permanent
    )

    match = re.search(
        r'(?:setelah|masih|jeda)\s+(\d+)\s+detik',
        text
    )

    return {
        'auto_retry': allowed,
        'retry_after': int(match.group(1)) if match and allowed else 0,
    }