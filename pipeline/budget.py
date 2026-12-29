"""Pelacakan kuota panggilan API yang aman untuk worker server (Flask-safe)."""


class BudgetExceededError(RuntimeError):
    """Batas panggilan API tercapai; pekerjaan dapat dilanjutkan dari cache."""


from contextvars import ContextVar
from functools import wraps
from inspect import signature

remaining = None
_limit = ContextVar("astra_remaining", default=None)


def scoped(fn):
    """Isolasi kuota service per panggilan dan pulihkan saat terjadi error."""
    sig = signature(fn)

    @wraps(fn)
    def run(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        limit = bound.arguments.get("max_calls")
        if limit is None:
            return fn(*args, **kwargs)
        if type(limit) is not int or limit < 0:
            raise ValueError("Batas panggilan harus bilangan bulat nonnegatif")
        token = _limit.set(limit)
        try:
            return fn(*args, **kwargs)
        finally:
            _limit.reset(token)

    return run


def spend():
    global remaining
    left = _limit.get()
    if left is not None:
        if left <= 0:
            raise BudgetExceededError("Batas panggilan sesi tercapai")
        _limit.set(left - 1)
        return
    if remaining is not None:
        if remaining <= 0:
            raise BudgetExceededError(
                "Batas panggilan tercapai. Jalankan ulang untuk melanjutkan dari cache."
            )
        remaining -= 1
