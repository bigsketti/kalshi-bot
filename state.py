"""Last Kalshi account read, shared with the status page."""

from __future__ import annotations

import threading

_lock = threading.Lock()
_account = None


def set_account(view) -> None:
    global _account
    with _lock:
        _account = view


def get_account():
    with _lock:
        return _account
