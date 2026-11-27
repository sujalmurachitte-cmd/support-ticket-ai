import smtplib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import mailer  # noqa: E402

SMTP_KEYS = ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "SMTP_FROM")


class FakeSMTP:
    """Records what the mailer does instead of talking to a real server."""
    instances: list["FakeSMTP"] = []
    fail_login = False
    drop_ports: set[int] = set()  # ports whose server hangs up after the greeting

    def __init__(self, host, port, timeout=None, context=None):
        self.host, self.port, self.sent, self.login_args, self.tls = host, port, [], None, False
        FakeSMTP.instances.append(self)

    def ehlo(self):
        if self.port in FakeSMTP.drop_ports:
            raise smtplib.SMTPServerDisconnected("Connection unexpectedly closed")

    def has_extn(self, name):
        return name == "starttls"

    def starttls(self, context=None):
        self.tls = True

    def login(self, user, password):
        if FakeSMTP.fail_login:
            raise smtplib.SMTPAuthenticationError(535, b"bad credentials")
        self.login_args = (user, password)

    def send_message(self, msg):
        self.sent.append(msg)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for k in SMTP_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(mailer, "LOG_PATH", tmp_path / "sent.jsonl")
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    monkeypatch.setattr(smtplib, "SMTP_SSL", FakeSMTP)
    FakeSMTP.instances, FakeSMTP.fail_login, FakeSMTP.drop_ports = [], False, set()


def gmail(monkeypatch, password="abcd efgh ijkl mnop"):
    monkeypatch.setenv("SMTP_USER", "team@gmail.com")
    monkeypatch.setenv("SMTP_PASSWORD", password)


def test_dry_run_without_credentials(monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.gmail.com")  # host alone is not enough
    assert mailer.missing_settings() == ["SMTP_USER", "SMTP_PASSWORD", "SMTP_FROM"]
    rec = mailer.send_reply("c@example.com", "Re: hi", "Hello")
    assert rec["status"] == "dry_run" and not FakeSMTP.instances
    assert mailer.read_log()[0]["status"] == "dry_run"


def test_gmail_inferred_and_sent(monkeypatch):
    gmail(monkeypatch)
    assert mailer.is_configured()
    rec = mailer.send_reply("c@example.com", "Re: refund", "Your refund is on its way.", ticket_id="T1")
    assert rec["status"] == "sent", rec["error"]
    srv = FakeSMTP.instances[0]
    assert (srv.host, srv.port, srv.tls) == ("smtp.gmail.com", 587, True)
    assert srv.login_args == ("team@gmail.com", "abcdefghijklmnop")  # spaces removed
    msg = srv.sent[0]
    assert msg["To"] == "c@example.com" and msg["From"] == "team@gmail.com" and msg["Date"]


def test_ssl_port_and_custom_from(monkeypatch):
    gmail(monkeypatch)
    monkeypatch.setenv("SMTP_PORT", "465")
    monkeypatch.setenv("SMTP_FROM", "Support Team <team@gmail.com>")
    rec = mailer.send_reply("c@example.com", "Re: x", "Body")
    assert rec["status"] == "sent"
    assert FakeSMTP.instances[0].port == 465 and FakeSMTP.instances[0].sent[0]["From"] == "Support Team <team@gmail.com>"


def test_auth_error_is_explained(monkeypatch):
    gmail(monkeypatch, password="wrong")
    FakeSMTP.fail_login = True
    rec = mailer.send_reply("c@example.com", "Re: x", "Body")
    assert rec["status"] == "failed" and "App Password" in rec["error"]


def test_send_test_goes_to_sender(monkeypatch):
    gmail(monkeypatch)
    monkeypatch.setenv("SMTP_FROM", "Support Team <team@gmail.com>")
    rec = mailer.send_test()
    assert rec["status"] == "sent" and rec["to"] == "team@gmail.com"


def test_blocks_placeholders_and_bad_address(monkeypatch):
    gmail(monkeypatch)
    with pytest.raises(ValueError):
        mailer.send_reply("not-an-email", "Re: x", "Body")
    with pytest.raises(ValueError):
        mailer.send_reply("c@example.com", "Re: x", "Dear [NAME], ...")


def test_falls_back_to_ssl_port_when_587_is_cut_off(monkeypatch):
    gmail(monkeypatch)
    FakeSMTP.drop_ports = {587}
    rec = mailer.send_reply("c@example.com", "Re: x", "Body")
    assert rec["status"] == "sent", rec["error"]
    assert [s.port for s in FakeSMTP.instances] == [587, 465] and FakeSMTP.instances[1].sent


def test_reports_each_port_when_all_fail(monkeypatch):
    gmail(monkeypatch)
    FakeSMTP.drop_ports = {587, 465}
    rec = mailer.send_reply("c@example.com", "Re: x", "Body")
    assert rec["status"] == "failed"
    assert "port 587, greeting" in rec["error"] and "port 465, greeting" in rec["error"]
    assert "closed the connection" in rec["error"]


def test_wrong_password_is_not_retried(monkeypatch):
    gmail(monkeypatch, password="wrong")
    FakeSMTP.fail_login = True
    mailer.send_reply("c@example.com", "Re: x", "Body")
    assert len(FakeSMTP.instances) == 1


def test_gmail_login_hangup_is_explained(monkeypatch):
    gmail(monkeypatch)

    def hang_up(self, user, password):
        raise smtplib.SMTPServerDisconnected("Connection unexpectedly closed")
    monkeypatch.setattr(FakeSMTP, "login", hang_up)
    rec = mailer.send_reply("c@example.com", "Re: x", "Body")
    assert rec["status"] == "failed" and "blocked the sign-in" in rec["error"]
