"""Satu panggilan HTTPS di proses terpisah agar batas waktu mencakup pembacaan respons."""

import http.client
import json
import sys
import urllib.error


def run():
    from llm import _https as send

    data = json.load(sys.stdin.buffer)
    try:
        return ["ok", send(data["url"], data["key"], data["body"])]
    except urllib.error.HTTPError as exc:
        return [
            "http",
            exc.code,
            exc.headers.get("Retry-After", ""),
            exc.read(4096).decode(errors="replace"),
        ]
    except TimeoutError:
        return ["timeout"]
    except (OSError, http.client.HTTPException):
        return ["network"]
    except ValueError:
        return ["bad_json"]


if __name__ == "__main__":
    try:
        result = run()
    except Exception:
        result = ["worker_error"]
    sys.stdout.buffer.write(json.dumps(result).encode())
