"""Send agent-approved replies to customers over SMTP.

Configure in .env (or the environment):
    SMTP_HOST=smtp.gmail.com
    SMTP_PORT=587               # 587 = STARTTLS, 465 = SSL
    SMTP_USER=you@gmail.com
    SMTP_PASSWORD=app-password  # Gmail: create an App Password, not your normal password
    SMTP_FROM="Support Team <you@gmail.com>"   # optional, defaults to SMTP_USER

Without SMTP_HOST, send_reply() runs in dry-run mode: nothing leaves the machine, but the
message is still written to logs/sent_emails.jsonl so the flow can be demoed.
"""
from __future__ import annotations

import json
import os
import re
import smtplib
import ssl
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import make_msgid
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


def config() -> dict:
    user = os.getenv("SMTP_USER", "")
    return {
        "host": os.getenv("SMTP_HOST", ""),
        "port": int(os.getenv("SMTP_PORT", "587") or 587),
        "user": user,
        "password": os.getenv("SMTP_PASSWORD", ""),
        "sender": os.getenv("SMTP_FROM", "") or user,
    }


def is_configured() -> bool:
    c = config()
    return bool(c["host"] and c["sender"])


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
    msg.set_content(body)
    try:
        ctx = ssl.create_default_context()
        if c["port"] == 465:
            server = smtplib.SMTP_SSL(c["host"], c["port"], context=ctx, timeout=30)
        else:
            server = smtplib.SMTP(c["host"], c["port"], timeout=30)
            server.ehlo()
            if server.has_extn("starttls"):
                server.starttls(context=ctx)
                server.ehlo()
        with server:
            if c["user"] and c["password"]:
                server.login(c["user"], c["password"])
            server.send_message(msg)
        rec["status"] = "sent"
    except Exception as e:  # noqa: BLE001 - surfaced to the agent and logged
        rec["status"], rec["error"] = "failed", str(e)
    _log(rec)
    return rec
