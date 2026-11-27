import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import auth  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("APP_USERNAME", raising=False)
    monkeypatch.delenv("APP_PASSWORD", raising=False)


def test_default_credentials():
    assert auth.using_defaults()
    assert auth.check("admin", "Support@2026")
    assert auth.check("  Admin ", "Support@2026")   # username is trimmed and case-insensitive
    assert not auth.check("admin", "support@2026")  # password is case-sensitive
    assert not auth.check("", "")


def test_secrets_override_defaults(monkeypatch):
    monkeypatch.setenv("APP_USERNAME", "examiner")
    monkeypatch.setenv("APP_PASSWORD", "s3cret!")
    assert not auth.using_defaults()
    assert auth.check("examiner", "s3cret!")
    assert not auth.check("admin", "Support@2026")


def test_lockout_after_too_many_failures():
    clock = [1000.0]
    state = {}
    t = auth.Throttle(state, now=lambda: clock[0])
    for _ in range(auth.MAX_ATTEMPTS - 1):
        t.fail()
        assert t.locked_for() == 0
    t.fail()
    assert t.locked_for() == auth.LOCKOUT_SECONDS
    clock[0] += auth.LOCKOUT_SECONDS
    assert t.locked_for() == 0
    t.fail()
    t.reset()
    assert "auth_failures" not in state
