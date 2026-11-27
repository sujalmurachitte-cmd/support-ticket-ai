"""Feature engineering: hand-crafted text/time features + TF-IDF builders.

Only information available WHEN THE TICKET ARRIVES is used (see reports/leakage_checklist.md).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

URGENCY_WORDS = ["urgent", "asap", "as soon as possible", "immediately", "emergency", "critical",
                 "today", "now", "help"]
RISK_WORDS = ["lawyer", "court", "fraud", "chargeback", "hacked", "stolen", "legal", "police"]
NEGATIVE_WORDS = ["worst", "terrible", "rude", "disappointed", "unacceptable", "angry", "never",
                  "not", "still", "again", "complaint"]

# Columns that must never be used as inputs (post-resolution / identifiers / PII)
LEAKAGE_COLUMNS = ["status", "resolution", "resolved_at", "first_response_minutes",
                   "customer_satisfaction"]
NON_FEATURE_COLUMNS = ["ticket_id", "customer_name", "customer_email"]
ALLOWED_INPUTS = ["subject", "description", "channel", "created_at", "product"]


def _count(text: str, words: list[str]) -> int:
    t = text.lower()
    return sum(len(re.findall(r"\b" + re.escape(w) + r"\b", t)) for w in words)


def text_features(raw_text: str) -> dict:
    """Features from the *raw-ish* text (case and punctuation still present)."""
    raw_text = raw_text or ""
    letters = [c for c in raw_text if c.isalpha()]
    words = raw_text.split()
    return {
        "char_count": len(raw_text),
        "word_count": len(words),
        "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "n_exclamation": raw_text.count("!"),
        "n_question": raw_text.count("?"),
        "has_question": int("?" in raw_text),
        "has_exclamation": int("!" in raw_text),
        "upper_ratio": (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0,
        "n_urgency_words": _count(raw_text, URGENCY_WORDS),
        "n_risk_words": _count(raw_text, RISK_WORDS),
        "n_negative_words": _count(raw_text, NEGATIVE_WORDS),
        "has_order_id": int("[ORDER_ID]" in raw_text or "tok_order" in raw_text),
        "has_money": int(bool(re.search(r"\$\s?\d", raw_text))),
    }


def time_features(ts: pd.Timestamp | None) -> dict:
    if ts is None or pd.isna(ts):
        return {"hour": -1, "day_of_week": -1, "is_weekend": 0, "is_business_hours": 0, "month": -1}
    return {
        "hour": ts.hour,
        "day_of_week": ts.dayofweek,
        "is_weekend": int(ts.dayofweek >= 5),
        "is_business_hours": int(9 <= ts.hour < 18 and ts.dayofweek < 5),
        "month": ts.month,
    }


def build_feature_frame(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    tf = pd.DataFrame([text_features(t) for t in df[text_col]], index=df.index)
    tm = pd.DataFrame([time_features(t) for t in pd.to_datetime(df["created_at"])], index=df.index)
    return pd.concat([tf, tm], axis=1)


class HandcraftedFeatures(BaseEstimator, TransformerMixin):
    """sklearn transformer: list/Series of raw text -> numeric matrix of text_features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = [list(text_features(t).values()) for t in X]
        return np.asarray(rows, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(list(text_features("x").keys()))


def make_tfidf(ngram_range=(1, 2), min_df=2, max_df=0.9, max_features=30000,
               sublinear_tf=True, analyzer="word") -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=max_df,
                           max_features=max_features, sublinear_tf=sublinear_tf,
                           analyzer=analyzer)
