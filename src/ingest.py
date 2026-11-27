"""Turn uploaded files (Excel / CSV / PDF) into a normalised ticket table.

Output columns: ticket_id, subject, description, channel, customer_email, customer_name
"""
from __future__ import annotations

import io
import re

import pandas as pd

from src.preprocessing import EMAIL_RE

CHANNELS = ["Email", "Chat", "Web Form", "Phone", "Social Media"]
COLUMNS = ["ticket_id", "subject", "description", "channel", "customer_email", "customer_name"]

# lower-cased, non-alphanumerics stripped -> canonical column
ALIASES = {
    "ticket_id": ["ticketid", "id", "ticketno", "ticketnumber", "caseid", "caseno", "reference", "ref"],
    "subject": ["subject", "ticketsubject", "title", "summary", "issue", "topic"],
    "description": ["description", "ticketdescription", "body", "message", "text", "details", "content",
                    "complaint", "query", "issuedescription", "ticket"],
    "channel": ["channel", "ticketchannel", "source", "medium"],
    "customer_email": ["customeremail", "email", "emailid", "mail", "emailaddress", "customermail", "from"],
    "customer_name": ["customername", "name", "customer", "fullname", "clientname"],
}

SUBJECT_LINE_RE = re.compile(r"^\s*(?:subject|title|re)\s*[:\-]\s*(.+)$", re.IGNORECASE | re.MULTILINE)


def _key(col: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(col).lower())


def _normalise_channel(v) -> str:
    s = str(v or "").strip().lower()
    for c in CHANNELS:
        if s == c.lower() or s.replace("-", " ") == c.lower():
            return c
    if "social" in s or s in {"twitter", "facebook", "instagram", "x"}:
        return "Social Media"
    if "web" in s or "form" in s or "portal" in s:
        return "Web Form"
    if "chat" in s:
        return "Chat"
    if "phone" in s or "call" in s:
        return "Phone"
    return "Email"


def first_email(text: str) -> str:
    m = EMAIL_RE.search(text or "")
    return m.group(0).rstrip(".") if m else ""


def map_columns(df: pd.DataFrame) -> dict[str, str]:
    """Return {canonical: original column} for the columns we recognise."""
    found: dict[str, str] = {}
    keys = {_key(c): c for c in df.columns}
    for canon, names in ALIASES.items():
        for n in names:
            if n in keys and keys[n] not in found.values():
                found[canon] = keys[n]
                break
    return found


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    mapping = map_columns(df)
    if "description" not in mapping and "subject" not in mapping:
        raise ValueError("Couldn't find a ticket text column. Expected a column such as "
                         "'description', 'message', 'body' or 'subject'. Found: " + ", ".join(map(str, df.columns)))
    out = pd.DataFrame({canon: df[orig] for canon, orig in mapping.items()})
    for c in COLUMNS:
        if c not in out:
            out[c] = ""
    out = out[COLUMNS].fillna("").astype(str).apply(lambda s: s.str.strip())
    out["channel"] = out["channel"].map(_normalise_channel)
    # fall back to an address written inside the ticket text
    missing = out["customer_email"] == ""
    out.loc[missing, "customer_email"] = (out.loc[missing, "subject"] + " " + out.loc[missing, "description"]).map(first_email)
    out.loc[out["ticket_id"] == "", "ticket_id"] = [f"T-{i + 1:04d}" for i in out.index[out["ticket_id"] == ""]]
    out = out[(out["subject"] + out["description"]).str.len() >= 5].reset_index(drop=True)
    return out


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        df = pd.read_excel(io.BytesIO(data))
    elif name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(data))
    else:
        raise ValueError(f"Unsupported spreadsheet type: {filename}")
    return normalise(df)


def _ticket_from_text(text: str, ticket_id: str) -> dict:
    text = re.sub(r"[ \t]+", " ", text).strip()
    m = SUBJECT_LINE_RE.search(text)
    if m:
        subject = m.group(1).strip()[:300]
        body = (text[:m.start()] + text[m.end():]).strip()
    else:
        first = text.split("\n", 1)[0].strip()
        subject = first[:120] if len(first) <= 120 else ""
        body = text
    return {"ticket_id": ticket_id, "subject": subject, "description": body[:10000], "channel": "Email",
            "customer_email": first_email(text), "customer_name": ""}


def read_pdf(data: bytes, filename: str, per_page: bool = False) -> pd.DataFrame:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [(p.extract_text() or "").strip() for p in reader.pages]
    stem = re.sub(r"\.pdf$", "", filename, flags=re.IGNORECASE)
    if per_page:
        rows = [_ticket_from_text(t, f"{stem}-p{i + 1}") for i, t in enumerate(pages) if len(t) >= 5]
    else:
        joined = "\n".join(pages)
        rows = [_ticket_from_text(joined, stem)] if len(joined) >= 5 else []
    if not rows:
        raise ValueError(f"No text found in {filename} (scanned image PDFs need OCR first).")
    return pd.DataFrame(rows, columns=COLUMNS)


def read_upload(data: bytes, filename: str, pdf_per_page: bool = False) -> pd.DataFrame:
    if filename.lower().endswith(".pdf"):
        return read_pdf(data, filename, per_page=pdf_per_page)
    return read_table(data, filename)
