"""Text cleaning and PII masking utilities shared by notebooks, training, API and UI.

Design choices (see reports/text_cleaning_report.md):
  * negations such as "not", "no", "never", "won't" are preserved - they flip meaning
    ("delivered" vs "not delivered")
  * punctuation is reduced but "!" and "?" are counted as features before removal
  * PII is masked BEFORE text leaves the service (e.g. to an external LLM)
"""
from __future__ import annotations

import html
import re
from typing import Iterable

import pandas as pd

# --- PII patterns -----------------------------------------------------------
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){9,12}\d")
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,16}\b")
ORDER_RE = re.compile(r"\bORD-\d{4,}\b", re.IGNORECASE)
# Intro phrase is case-insensitive, but the NAME must be Capitalised (or ALL-CAPS in a shouted
# ticket). A case-insensitive name pattern would turn "I am not receiving" into "I am [NAME]".
NAME_INTRO_RE = re.compile(
    r"\b(?i:this\s+is|my\s+name\s+is|i\s+am|i'm)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)(?=[\s.,!]|$)"
)
# shouted tickets: "HI, THIS IS ROHAN BROWN." (intro must also be upper-case)
NAME_INTRO_CAPS_RE = re.compile(r"\b(?:THIS\s+IS|MY\s+NAME\s+IS)\s+([A-Z]{2,}(?:\s+[A-Z]{2,})?)(?=[\s.,!]|$)")
NOT_NAMES = {"Not", "NOT", "Very", "VERY", "Unable", "UNABLE", "Travelling", "TRAVELLING", "Extremely",
             "EXTREMELY", "Still", "STILL", "So", "SO", "The", "THE", "Your", "YOUR", "Writing", "WRITING",
             "URGENT", "Urgent", "CRITICAL", "Critical", "ASAP", "EMERGENCY", "Emergency", "A", "AN",
             "Ridiculous", "RIDICULOUS", "Unacceptable", "UNACCEPTABLE", "Frustrated", "FRUSTRATED"}

HTML_TAG_RE = re.compile(r"<[^>]+>")
SIGNATURE_RE = re.compile(r"sent from my (?:iphone|android|ipad)", re.IGNORECASE)
WS_RE = re.compile(r"\s+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s'_-]")

# A small English stop-word list WITHOUT negations. Words like "not" are kept
# deliberately because "not delivered" and "delivered" are different tickets.
NEGATIONS = {"no", "not", "never", "none", "nor", "cannot", "can't", "won't", "don't", "didn't",
             "doesn't", "isn't", "wasn't", "haven't", "hasn't", "couldn't", "wouldn't"}
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "at", "by", "for", "with", "about", "to", "from",
    "in", "on", "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did", "have",
    "has", "had", "i", "me", "my", "we", "our", "you", "your", "it", "its", "this", "that", "these",
    "those", "he", "she", "they", "them", "his", "her", "their", "so", "as", "than", "too", "very",
    "can", "will", "just", "would", "could", "should", "there", "here", "also", "hi", "hello",
    "thanks", "thank", "regards", "cheers", "please",
} - NEGATIONS

ABBREVIATIONS = {
    r"\bpls\b": "please", r"\bplz\b": "please", r"\bu\b": "you", r"\bur\b": "your",
    r"\bbcoz\b": "because", r"\bacct\b": "account", r"\bthx\b": "thanks", r"\brecieved\b": "received",
    r"\bdeliverd\b": "delivered", r"\bpasword\b": "password", r"\brefnd\b": "refund",
    r"\basap\b": "as soon as possible",
}


def mask_pii(text: str | None) -> str:
    """Replace e-mails, phone/card numbers, order ids and self-introduced names with tokens."""
    if not isinstance(text, str):
        return ""
    t = EMAIL_RE.sub("[EMAIL]", text)
    t = CARD_RE.sub("[NUMBER]", t)
    t = PHONE_RE.sub("[PHONE]", t)
    t = ORDER_RE.sub("[ORDER_ID]", t)
    t = NAME_INTRO_RE.sub(_mask_name, t)
    t = NAME_INTRO_CAPS_RE.sub(_mask_name, t)
    return t


def _mask_name(m: re.Match) -> str:
    name = m.group(1)
    if name.split()[0] in NOT_NAMES:
        return m.group(0)
    return m.group(0).replace(name, "[NAME]")


def strip_markup(text: str) -> str:
    t = html.unescape(text)
    t = HTML_TAG_RE.sub(" ", t)
    t = SIGNATURE_RE.sub(" ", t)
    return t


def normalize_whitespace(text: str) -> str:
    return WS_RE.sub(" ", text).strip()


def expand_abbreviations(text: str) -> str:
    for pat, rep in ABBREVIATIONS.items():
        text = re.sub(pat, rep, text)
    return text


def basic_clean(text: str | None) -> str:
    """Human-readable clean: no markup, normalised whitespace, PII masked. Case preserved."""
    if not isinstance(text, str):
        return ""
    return normalize_whitespace(mask_pii(normalize_whitespace(strip_markup(text))))


def clean_for_model(text: str | None, remove_stopwords: bool = False) -> str:
    """Model-ready clean text: lower-case, abbreviations expanded, punctuation removed,
    negations preserved. Stop-word removal is optional (TF-IDF handles common words well)."""
    t = basic_clean(text).lower()
    t = expand_abbreviations(t)
    # placeholder tokens -> single words so they survive punctuation removal
    t = (t.replace("[email]", " tok_email ").replace("[phone]", " tok_phone ")
          .replace("[order_id]", " tok_order ").replace("[name]", " tok_name ")
          .replace("[number]", " tok_number "))
    t = re.sub(r"\$\s?\d+(?:\.\d+)?", " tok_money ", t)
    t = re.sub(r"\be\d{3}\b", " tok_errcode ", t)
    t = NON_ALNUM_RE.sub(" ", t)
    t = normalize_whitespace(t)
    if remove_stopwords:
        t = " ".join(w for w in t.split() if w not in STOPWORDS)
    return t


def tokenize(text: str) -> list[str]:
    return clean_for_model(text).split()


def combine_subject_description(subject: str | None, description: str | None) -> str:
    s = subject if isinstance(subject, str) else ""
    d = description if isinstance(description, str) else ""
    return f"{s}. {d}".strip(". ").strip()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Full Level-1 cleaning pipeline applied to the raw export."""
    out = df.copy()
    out["subject"] = out["subject"].fillna("")
    out["description"] = out["description"].fillna("")
    # drop tickets with no text at all - nothing to route
    out = out[(out["subject"].str.strip() != "") | (out["description"].str.strip() != "")]
    # duplicate submissions: same subject+description+channel+created_at
    out = out.drop_duplicates(subset=["subject", "description", "channel", "created_at"])
    out["created_at"] = pd.to_datetime(out["created_at"], errors="coerce")
    out["subject_clean"] = out["subject"].map(basic_clean)
    out["description_clean"] = out["description"].map(basic_clean)
    out["text"] = [combine_subject_description(s, d)
                   for s, d in zip(out["subject_clean"], out["description_clean"])]
    out["text_model"] = out["text"].map(clean_for_model)
    return out.reset_index(drop=True)


def iter_clean(texts: Iterable[str]) -> list[str]:
    return [clean_for_model(t) for t in texts]
