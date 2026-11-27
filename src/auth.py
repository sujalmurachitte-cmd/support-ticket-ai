"""Simple sign-in for the dashboard.

Credentials come from APP_USERNAME / APP_PASSWORD (Streamlit secrets or .env).
If they are not set, the defaults below are used - change them before sharing the app,
because anything in this file is visible in the public repository.
"""
from __future__ import annotations

import hmac
import os
import time

DEFAULT_USERNAME = "admin"
DEFAULT_PASSWORD = "Support@2026"
MAX_ATTEMPTS = 5          # wrong passwords allowed before a lockout
LOCKOUT_SECONDS = 60


def credentials() -> tuple[str, str]:
    user = (os.getenv("APP_USERNAME") or "").strip() or DEFAULT_USERNAME
    password = (os.getenv("APP_PASSWORD") or "").strip() or DEFAULT_PASSWORD
    return user, password


def using_defaults() -> bool:
    return credentials() == (DEFAULT_USERNAME, DEFAULT_PASSWORD)


def check(username: str, password: str) -> bool:
    """Constant-time comparison; the username is case-insensitive."""
    user, pw = credentials()
    ok_user = hmac.compare_digest((username or "").strip().lower().encode(), user.lower().encode())
    ok_pw = hmac.compare_digest((password or "").encode(), pw.encode())
    return ok_user and ok_pw


class Throttle:
    """Counts failed attempts in one session and locks it briefly after too many."""

    def __init__(self, state: dict, now=time.time):
        self.state, self.now = state, now

    def locked_for(self) -> int:
        until = self.state.get("auth_locked_until", 0)
        return max(0, int(until - self.now() + 0.999))

    def fail(self) -> None:
        n = self.state.get("auth_failures", 0) + 1
        self.state["auth_failures"] = n
        if n >= MAX_ATTEMPTS:
            self.state["auth_locked_until"] = self.now() + LOCKOUT_SECONDS
            self.state["auth_failures"] = 0

    def reset(self) -> None:
        self.state.pop("auth_failures", None)
        self.state.pop("auth_locked_until", None)
