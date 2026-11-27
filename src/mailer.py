"""Send agent-approved replies to customers over SMTP.

Configure in .env (or the environment):
    SMTP_HOST=smtp.gmail.com
    SMTP_PORT=587               # 587 = STARTTLS, 465 = SSL
    SMTP_USER=you@gmail.com
    SMTP_PASSWORD=app-password  # Gmail: create an App Password, not your normal password
    SMTP_FROM="Support Team <you@gmail.com>"   # optional, defaults to SMTP_USER

On Streamlit Community Cloud put the same keys in the app's Settings -> Secrets instead of .env.
For a Gmail / Outlook / Yahoo address SMTP_HOST and SMTP_PORT can be left out - they are inferred.

Until SMTP_USER and SMTP_PASSWORD are set, send_reply() runs in dry-run mode: nothing leaves the
machine, but the message is still written to logs/sent_emails.jsonl so the flow can be demoed.
"""
from __future__ import annotations

import json
import os
import re
import smtplib
import ssl
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "sent_emails.jsonl"
ADDRESS_RE = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
PLACEHOLDER_RE = re.compile(r"\[(?:NAME|EMAIL|PHONE|ORDER_ID|CARD)\]")


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader (no extra dependency). Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split(" #", 1)[0].strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k.strip(), v)


load_dotenv()


KNOWN_HOSTS = {
    "gmail.com": "smtp.gmail.com", "googlemail.com": "smtp.gmail.com",
    "outlook.com": "smtp-mail.outlook.com", "hotmail.com": "smtp-mail.outlook.com",
    "live.com": "smtp-mail.outlook.com", "yahoo.com": "smtp.mail.yahoo.com",
}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _env(key: str) -> str:
    return (os.getenv(key) or "").strip().strip('"').strip("'")


def config() -> dict:
    user = _env("SMTP_USER")
    host = _env("SMTP_HOST") or KNOWN_HOSTS.get(user.rpartition("@")[2].lower(), "")
    try:
        port = int(_env("SMTP_PORT") or 587)
    except ValueError:
        port = 587
    password = _env("SMTP_PASSWORD")
    if host.endswith("gmail.com"):
        password = password.replace(" ", "")  # Google shows app passwords as "abcd efgh ijkl mnop"
    return {"host": host, "port": port, "user": user, "password": password,
            "sender": _env("SMTP_FROM") or user}


def missing_settings() -> list[str]:
    """Which settings still have to be filled in before real e-mails can be sent."""
    c = config()
    out = []
    if not c["host"]:
        out.append("SMTP_HOST")
    if c["host"] not in LOCAL_HOSTS:  # a local relay/debug server needs no login
        if not c["user"]:
            out.append("SMTP_USER")
        if not c["password"]:
            out.append("SMTP_PASSWORD")
    if not c["sender"]:
        out.append("SMTP_FROM")
    return out


def is_configured() -> bool:
    return not missing_settings()


def _ssl_context() -> ssl.SSLContext:
    """Prefer certifi's CA bundle: python.org builds on macOS ship without system certificates."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


class _SendError(Exception):
    def __init__(self, stage: str, cause: Exception):
        super().__init__(f"{stage}: {cause}")
        self.stage, self.cause = stage, cause


def _deliver(c: dict, port: int, msg: EmailMessage) -> None:
    """One delivery attempt on one port; raises _SendError naming the step that failed."""
    ctx = _ssl_context()
    stage = "connecting"
    try:
        if port == 465:
            server = smtplib.SMTP_SSL(c["host"], port, context=ctx, timeout=30)
        else:
            server = smtplib.SMTP(c["host"], port, timeout=30)
        with server:
            stage = "greeting"
            server.ehlo()
            if port != 465 and server.has_extn("starttls"):
                stage = "starting TLS"
                server.starttls(context=ctx)
                server.ehlo()
            if c["user"] and c["password"]:
                stage = "logging in"
                server.login(c["user"], c["password"])
            stage = "sending"
            server.send_message(msg)
    except Exception as e:  # noqa: BLE001 - wrapped with the failing step
        raise _SendError(stage, e) from e


def _friendly_error(e: Exception, host: str) -> str:
    if isinstance(e, smtplib.SMTPAuthenticationError):
        if "gmail" in host:
            return ("Gmail rejected the login. Use a 16-character App Password (Google Account -> Security -> "
                    "2-Step Verification -> App passwords), not your normal password.")
        return "The mail server rejected the username / password."
    if isinstance(e, smtplib.SMTPRecipientsRefused):
        return "The mail server refused the recipient address."
    if isinstance(e, smtplib.SMTPServerDisconnected):
        return f"{host} closed the connection ({e})"
    if isinstance(e, OSError):  # includes SMTPConnectError, timeouts, DNS and TLS failures
        return f"could not connect to {host} ({e})"
    return f"{type(e).__name__}: {e}"


def valid_address(addr: str) -> bool:
    return bool(ADDRESS_RE.match((addr or "").strip()))


def _log(record: dict) -> None:
    LOG_PATH.parent.mkdir(exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record) + "\n")


def read_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    out = []
    for line in LOG_PATH.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out[::-1]


def send_reply(to: str, subject: str, body: str, ticket_id: str = "") -> dict:
    """Send one e-mail. Returns the log record (status: sent | dry_run | failed)."""
    to = (to or "").strip()
    if not valid_address(to):
        raise ValueError(f"Invalid customer e-mail address: {to!r}")
    if not body.strip():
        raise ValueError("Reply body is empty.")
    if PLACEHOLDER_RE.search(body):
        raise ValueError("Reply still contains masked placeholders such as [NAME] or [ORDER_ID]. "
                         "Replace them with real values before sending.")

    c = config()
    rec = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "ticket_id": ticket_id,
           "to": to, "subject": subject, "body": body, "status": "dry_run", "error": ""}
    if not is_configured():
        _log(rec)
        return rec

    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = c["sender"], to, subject
    msg["Message-ID"] = make_msgid()
    msg["Date"] = formatdate(localtime=True)
    if c["user"] and c["user"] != c["sender"]:
        msg["Reply-To"] = c["sender"]
    msg.set_content(body)
    # Port 587 (STARTTLS) is sometimes cut off from cloud hosts; 465 (SSL) usually still works, and vice versa.
    ports = [c["port"]] + [p for p in (465, 587) if p != c["port"]]
    errors = []
    for port in ports:
        try:
            _deliver(c, port, msg)
            rec["status"], rec["error"] = "sent", ""
            break
        except _SendError as e:
            errors.append(f"port {port}, {e.stage}: {_friendly_error(e.cause, c['host'])}")
            if isinstance(e.cause, (smtplib.SMTPAuthenticationError, smtplib.SMTPRecipientsRefused)):
                break  # wrong password / bad address: another port won't help
    if rec["status"] != "sent":
        rec["status"], rec["error"] = "failed", " | ".join(errors)
        if "gmail" in c["host"] and errors and all(", logging in:" in e and "closed the connection" in e
                                                   for e in errors):
            rec["error"] = ("Gmail blocked the sign-in from this server. This usually happens on cloud hosts: "
                            "check the Gmail inbox for a 'Sign-in attempt blocked' / security alert and confirm "
                            "it was you, or send through an SMTP relay such as Brevo. Details: " + rec["error"])
    _log(rec)
    return rec


def send_test(to: str | None = None) -> dict:
    """Send a short test message (to the sender's own address by default) to verify the settings."""
    c = config()
    to = to or c["user"] or c["sender"]
    if "<" in to:
        to = to.split("<", 1)[1].rstrip(">")
    return send_reply(to, "Support Ticket Assistant - test e-mail",
                      "This is a test message from the Support Ticket Assistant.\n\n"
                      "If you can read it, e-mail sending is set up correctly.", ticket_id="TEST")
