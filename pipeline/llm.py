"""Routing eksplisit. Nama biasa memakai Gemini, compat:nama memakai satu endpoint HTTPS."""

import json
import os
import re
from urllib import error
from urllib import request as http
from urllib.parse import urlsplit

import api_pacing as pacing
import budget
import gemini_client
from assessment import digest, read
from document import STORAGE, save_json


class ModelResponseError(ValueError):
    """Respons model gagal validasi. Tangani sebelum ValueError masukan."""


def endpoint():
    value = os.getenv("ASTRA_COMPAT_URL", "").strip().rstrip("/")
    try:
        u = urlsplit(value)
        if (
            u.scheme != "https"
            or not u.hostname
            or u.username is not None
            or u.password
            or u.query
            or u.fragment
            or "\\" in value
            or re.search(r"\s", value)
            or u.path.endswith("/chat/completions")
            or u.port == 0
        ):
            raise ValueError()
    except ValueError:
        raise pacing.ApiPaused(
            "Atur ASTRA_COMPAT_URL ke base URL HTTPS tanpa kredensial, query atau /chat/completions."
        ) from None
    return value


def identity(model):
    if not isinstance(model, str) or not model.strip() or re.search(r"\s", model):
        raise pacing.ApiPaused("Nama model kosong atau tidak valid.")
    if model.startswith("compat:"):
        name = model[7:]
        if not name:
            raise pacing.ApiPaused("Gunakan compat:nama-model.")
        url = endpoint()
        route = dict(
            provider="compat",
            model=name,
            host=urlsplit(url).netloc,
            endpoint_id=digest(url)[:16],
            json_mode=os.getenv("ASTRA_JSON_MODE", "1") != "0",
        )
        effort = os.getenv("ASTRA_REASONING_EFFORT", "").strip().lower()
        if effort:
            if effort not in ("none", "low", "medium", "high"):
                raise pacing.ApiPaused("ASTRA_REASONING_EFFORT harus none, low, medium, atau high.")
            route["reasoning_effort"] = effort
        return route
    if ":" in model or model.lower().startswith("deepseek"):
        raise pacing.ApiPaused("Nama Gemini tanpa awalan. Untuk gateway gunakan compat:nama-model.")
    return dict(provider="gemini", model=model.removeprefix("models/"))


def routes(default):
    writer = os.getenv("ASTRA_GENERATOR_MODEL", "").strip() or default
    judge = os.getenv("ASTRA_REVIEW_MODEL", "").strip() or writer
    return writer, judge


def cache_path(model, content, schema=None, root=None, temperature=0):
    route = identity(model)
    if route["provider"] == "gemini":
        return gemini_client.cache_path(model, content, schema, root, temperature)
    key = digest(["chat62", route, content, schema, temperature])
    return (root or STORAGE / "responses") / (key + ".json")


def invalidate(model, content, schema=None, root=None, temperature=0):
    cache_path(model, content, schema, root, temperature).unlink(missing_ok=True)


class NoRedirect(http.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _https(url, key, body):
    req = http.Request(
        url + "/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    with http.build_opener(NoRedirect()).open(req, timeout=int(os.getenv("ASTRA_GATEWAY_TIMEOUT", "90"))) as response:
        return json.load(response)


def compact(schema):
    if "enum" in schema:
        return "string: pilih satu dari " + " | ".join(schema["enum"])
    if schema["type"] == "OBJECT":
        return {k: compact(v) for k, v in schema["properties"].items()}
    if schema["type"] == "ARRAY":
        return [compact(schema["items"])]
    return schema["type"].lower()


def check(value, schema, field="$"):
    typ = schema["type"]
    kinds = {"STRING": str, "BOOLEAN": bool, "INTEGER": int, "ARRAY": list, "OBJECT": dict}
    if type(value) is not kinds[typ] or ("enum" in schema and value not in schema["enum"]):
        raise TypeError("Tipe atau enum tidak sesuai di " + field)
    if typ == "OBJECT":
        for k in schema["required"]:
            if k not in value:
                raise KeyError(field + "." + k)
        for k, sub in schema["properties"].items():
            if k in value:
                check(value[k], sub, field + "." + k)
    if typ == "ARRAY":
        for item in value:
            check(item, schema["items"], field + "[]")


def contract(schema):
    if not schema:
        return "Keluarkan satu objek JSON."
    return (
        "Keluarkan hanya JSON. Setiap string dalam skema menjelaskan tipe nilai. "
        "Untuk pilihan bertanda | keluarkan satu string yang diizinkan, tanpa objek pembungkus. "
        "Array berisi elemen bertipe seperti contoh. Semua kolom wajib kecuali jika evidence_sufficient=false "
        "pada draf, saat itu cukup isi evidence_sufficient dan insufficient_reason. Jangan salin tipe sebagai nilai.\n"
        + json.dumps(compact(schema), ensure_ascii=False, separators=(",", ":"))
    )


def _tokens(usage):
    n = usage.get("total_tokens")
    if type(n) is int and n >= 0:
        return n
    a, b = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if type(a) is int and type(b) is int:
        return a + b
    return None


def send(url, key, body):
    import io
    import subprocess
    import sys
    from pathlib import Path
    from time import monotonic

    try:
        limit = int(os.getenv("ASTRA_GATEWAY_TIMEOUT", "90"))
        if not 10 <= limit <= 300:
            raise ValueError()
    except ValueError:
        raise pacing.ApiPaused("ASTRA_GATEWAY_TIMEOUT wajib 10 sampai 300 detik.") from None
    args = [sys.executable, str(Path(__file__).with_name("gateway_worker.py"))]
    packet = json.dumps(dict(url=url, key=key, body=body)).encode()
    env = {k: v for k, v in os.environ.items() if not k.upper().endswith(("_KEY", "_TOKEN"))}
    print(f"Gateway mulai, batas {limit} detik.", flush=True)
    start = monotonic()
    try:
        with subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env
        ) as proc:
            try:
                while True:
                    left = limit - (monotonic() - start)
                    if left <= 0:
                        raise TimeoutError()
                    try:
                        raw, _ = proc.communicate(packet, timeout=min(15, left))
                        break
                    except subprocess.TimeoutExpired:
                        packet = None
                        print(f"Gateway menunggu {monotonic() - start:.0f}/{limit} detik", flush=True)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
    except TimeoutError:
        raise
    except OSError:
        raise pacing.ApiPaused("Tidak dapat menjalankan gateway_worker.py") from None
    if proc.returncode or not raw:
        raise pacing.ApiPaused("Periksa file gateway_worker.py di folder proyek.")
    result = json.loads(raw)
    status = result[0]
    if status == "ok":
        return result[1]
    if status == "http":
        raise error.HTTPError(
            url, result[1], "gateway", {"Retry-After": result[2]}, io.BytesIO(result[3].encode())
        )
    if status == "timeout":
        raise TimeoutError()
    if status == "network":
        raise ConnectionError()
    if status == "bad_json":
        raise ValueError()
    raise pacing.ApiPaused("Gateway worker gagal. Periksa instalasi patch.")


class EnvelopeError(ValueError):
    pass


def unpack_chat(data):
    if not isinstance(data, dict):
        raise EnvelopeError("invalid_object")
    if data.get("error"):
        raise EnvelopeError("api_error_in_body")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise EnvelopeError("missing_choices")
    choice = choices[0]
    msg = choice.get("message")
    if choice.get("finish_reason") == "content_filter" or (isinstance(msg, dict) and msg.get("refusal")):
        raise EnvelopeError("filtered")
    if choice.get("finish_reason") in ("length", "max_tokens"):
        raise EnvelopeError("length")
    if not isinstance(msg, dict):
        raise EnvelopeError("missing_message")
    raw = msg.get("content")
    if isinstance(raw, list):
        raw = "".join(
            part["text"]
            for part in raw
            if isinstance(part, dict)
            and part.get("type") in ("text", "output_text")
            and isinstance(part.get("text"), str)
        )
    if not isinstance(raw, str) or not raw.strip():
        raise EnvelopeError("empty_content")
    return raw


def request(model, content, schema=None, root=None, refresh=False, temperature=0):
    route = identity(model)
    if route["provider"] == "gemini":
        kw = dict(temperature=temperature)
        if root is not None or refresh:
            kw.update(root=root, refresh=refresh)
        return gemini_client.request(model, content, schema, **kw)
    path = cache_path(model, content, schema, root, temperature)
    if path.exists() and not refresh:
        return read(path)
    key = os.getenv("ASTRA_COMPAT_KEY", "").strip()
    url = endpoint()
    try:
        limit = int(os.getenv("ASTRA_COMPAT_MAX_TOKENS", "16384"))
        if not 256 <= limit <= 32768:
            raise ValueError()
    except ValueError:
        raise pacing.ApiPaused("ASTRA_COMPAT_MAX_TOKENS harus 256 sampai 32768.") from None
    body = dict(
        model=route["model"],
        messages=[
            dict(role="user", content=content if schema is None else contract(schema) + "\n" + content)
        ],
        temperature=temperature,
        max_tokens=limit,
    )
    if route["json_mode"]:
        body["response_format"] = {"type": "json_object"}
    if route.get("reasoning_effort"):
        body["reasoning_effort"] = route["reasoning_effort"]
    schedule = path.parent / ".pacing"
    lane = "compat:" + route["endpoint_id"] + ":" + route["model"]
    for attempt in range(3):
        budget.spend()
        if not key or not key.isascii() or re.search(r"\s", key):
            raise pacing.ApiPaused("Atur ASTRA_COMPAT_KEY khusus host " + route["host"] + ".")
        print(f"Gateway upaya {attempt + 1}/3, cek jeda API", flush=True)
        pacing.reserve(schedule, lane)
        try:
            data = send(url, key, body.copy())
            raw = unpack_chat(data)
            raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.I).strip()
            usage = data.get("usage") or {}
            n = _tokens(usage) if isinstance(usage, dict) else None
            record = dict(
                raw=raw,
                usage=f"total_token_count={n}" if n is not None else None,
                tokens=n,
                reported_model=data.get("model"),
                route=route,
            )
        except error.HTTPError as exc:
            code = exc.code
            detail = exc.read(4096).decode(errors="replace").lower()
            exc.close()
            pacing.report(model, code, attempt)
            if (
                code in (400, 422)
                and "response_format" in detail
                and "response_format" in body
                and attempt < 2
            ):
                body.pop("response_format")
                print("Gateway menolak response_format. Mencoba JSON lewat instruksi.")
                continue
            if code not in (429, 408, 500, 502, 503, 504) or any(
                s in detail
                for s in (
                    "insufficient_quota",
                    "per day",
                    "daily quota",
                    "insufficient balance",
                    "insufficient credits",
                )
            ):
                raise pacing.ApiPaused(
                    f"Gateway HTTP {code}. Cek izin, kuota, model dan URL. Tidak diulang."
                ) from None
            exc.response = exc
            exc.details = detail
            hint = pacing.retry_after(exc)
            wait = max(3 * 2**attempt, int(hint) + 2 if hint is not None else 61 if code == 429 else 0)
        except TimeoutError:
            pacing.report(model, "timeout", attempt)
            raise pacing.ApiPaused(
                "Gateway timeout. Dijeda tanpa retry otomatis. Ulangi perintah yang sama untuk melanjutkan."
            ) from None
        except (error.URLError, ConnectionError, OSError):
            pacing.report(model, "network", attempt)
            wait = 4 * 2**attempt
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            reason = str(exc) if isinstance(exc, EnvelopeError) else "invalid_json_response"
            pacing.report(model, reason, attempt)
            if reason == "length":
                raise pacing.ApiPaused(
                    f"Gateway length. Respons terpotong pada batas {body['max_tokens']}. Cek batas provider dan ASTRA_COMPAT_MAX_TOKENS."
                ) from None
            if reason in ("filtered", "api_error_in_body", "invalid_object") or attempt >= 1:
                raise pacing.ApiPaused(
                    f"Gateway {reason}. Proses dijeda, lihat api_events.json. Tidak ada pergantian model."
                ) from None
            print(f"Gateway {reason}. Maksimal satu percobaan ulang untuk respons tidak lengkap.")
            wait = 5
        else:
            save_json(path, record)
            pacing.report(model, "ok", attempt, tokens=n)
            return record
        pacing.reserve(schedule, lane, wait)
        if attempt == 2 or wait > 180:
            raise pacing.ApiPaused(f"Gateway belum tersedia. Ulangi setelah {wait} detik.")
        print(f"Gateway tertunda. Coba lagi dalam {wait} detik bila anggaran cukup.")