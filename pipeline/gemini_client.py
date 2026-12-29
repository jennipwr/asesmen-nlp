"""Satu pintu Gemini API dengan cache aman, parameter temperature, dan error terpisah."""

import os
from functools import lru_cache

import api_pacing as pacing
import budget
from assessment import digest, read
from document import STORAGE, save_json


class GeminiConfigError(pacing.ApiPaused):
    """Konfigurasi Gemini API belum lengkap (mis. GEMINI_API_KEY kosong)."""


def key_name(model):
    import re

    name = model.removeprefix("models/")
    match = re.match(r"gemini-3\.([15])(?:-|$)", name)
    if match:
        return "GEMINI_3" + match[1] + "_API_KEY"
    return "GEMINI_API_KEY"


def client(model):
    var = key_name(model)
    if var == "GEMINI_31_API_KEY" and not any(
        os.getenv(n) for n in ("GEMINI_31_API_KEY", "GEMINI_35_API_KEY")
    ):
        var = "GEMINI_API_KEY"  # instalasi lama, hanya 3.1
    key = os.getenv(var, "").strip()
    if not key:
        raise GeminiConfigError(f"Atur {var} untuk {model}. Tidak berpindah proyek otomatis.")
    return _client_for_key(key)


@lru_cache(maxsize=4)
def _client_for_key(key):
    try:
        from google import genai
        from google.genai import types

        # Hindari retry ganda. Aplikasi menghitung setiap upaya terhadap --max-calls.
        http = types.HttpOptions(
            timeout=120_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
    except (ImportError, AttributeError, ValueError, TypeError):
        raise GeminiConfigError(
            "Gunakan python -m pip install -U google-genai agar opsi retry tersedia."
        ) from None
    return genai.Client(api_key=key, http_options=http)


def cache_path(model, content, schema=None, root=None, temperature=0):
    key_parts = [model, content, schema] if temperature == 0 else [model, content, schema, temperature]
    return (root or STORAGE / "responses") / (digest(key_parts) + ".json")


def invalidate(model, content, schema=None, root=None, temperature=0):
    """Hapus entri cache jika respons gagal validasi tahap berikutnya."""
    path = cache_path(model, content, schema, root, temperature)
    if path.exists():
        path.unlink()


def request(model, content, schema=None, root=None, refresh=False, temperature=0):
    path = cache_path(model, content, schema, root, temperature)
    if path.exists() and not refresh:
        return read(path)
    config = {"temperature": temperature, "response_mime_type": "application/json"}
    if schema:
        config["response_schema"] = schema
    for retry in range(3):
        budget.spend()
        api = client(model)
        pacing.reserve(path.parent / ".pacing", model)
        try:
            response = api.models.generate_content(model=model, contents=content, config=config)
            if not response.text:
                pacing.report(model, "empty", retry)
                raise pacing.ApiPaused(
                    "Respons Gemini kosong. Periksa model dan masukan sebelum melanjutkan."
                )
            record = dict(raw=response.text, usage=str(response.usage_metadata))
        except (budget.BudgetExceededError, pacing.ApiPaused):
            raise
        except Exception as exc:
            try:
                code, delay = pacing.recovery(exc, retry)
            except pacing.ApiPaused as stop:
                pacing.report(model, pacing.get_status(exc) or type(exc).__name__, retry)
                raise stop from None
            pacing.reserve(path.parent / ".pacing", model, delay)
            pacing.report(model, code, retry, delay)
            if retry >= 2 or delay > 180:
                raise pacing.ApiPaused(
                    f"Gemini {code}. Jeda {delay} detik. Lanjutkan nanti dengan perintah yang sama."
                ) from None
            print(
                f"Gemini {code}. Percobaan ulang {retry + 1}/2 setelah jeda {delay} detik jika anggaran tersedia.",
                flush=True,
            )
            continue
        save_json(path, record)
        pacing.report(model, "ok", retry, tokens=getattr(response.usage_metadata, "total_token_count", None))
        return record