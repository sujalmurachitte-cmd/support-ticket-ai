"""Train and save the production category + priority pipelines.

    python -m src.train

Writes:
    data/processed/tickets_clean.csv
    models/category_pipeline.joblib
    models/priority_pipeline.joblib
    models/metadata.json        (dataset hash, versions, metrics)

The model comparison that justifies these choices lives in
notebooks/06_nlp_machine_learning.ipynb.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from src.features import HandcraftedFeatures, make_tfidf
from src.preprocessing import clean_dataframe

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "support_tickets.csv"
PROCESSED = ROOT / "data" / "processed" / "tickets_clean.csv"
MODELS = ROOT / "models"
RANDOM_STATE = 42
MODEL_VERSION = "1.0.0"


def build_category_pipeline() -> Pipeline:
    """Word (1-2)-gram + character (3-5)-gram TF-IDF -> calibrated Linear SVM.
    Char n-grams make the model robust to typos like 'deliverd' / 'pasword'."""
    features = ColumnTransformer([
        ("word", make_tfidf(ngram_range=(1, 2), min_df=2), "text_model"),
        ("char", make_tfidf(ngram_range=(3, 5), min_df=3, max_features=40000,
                            analyzer="char_wb"), "text_model"),
    ])
    clf = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3)
    return Pipeline([("features", features), ("clf", clf)])



def build_priority_pipeline() -> Pipeline:
    """Priority depends on urgency cues ('URGENT!', 'lawyer', 'hacked'), shouting, channel
    and what the issue is - so we combine TF-IDF with hand-crafted signals + channel."""
    features = ColumnTransformer([
        ("word", make_tfidf(ngram_range=(1, 2), min_df=2), "text_model"),
        ("hand", Pipeline([("f", HandcraftedFeatures()), ("s", StandardScaler())]), "text"),
        ("channel", OneHotEncoder(handle_unknown="ignore"), ["channel"]),
    ])
    clf = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced")
    return Pipeline([("features", features), ("clf", clf)])


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def split(df: pd.DataFrame, target: str):
    return train_test_split(df, df[target], test_size=0.2, stratify=df[target],
                            random_state=RANDOM_STATE)


def evaluate(name, pipe, X_te, y_te) -> dict:
    pred = pipe.predict(X_te)
    m = {
        "accuracy": round(accuracy_score(y_te, pred), 4),
        "macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_te, pred, average="weighted"), 4),
        "per_class": classification_report(y_te, pred, output_dict=True, zero_division=0),
    }
    print(f"\n== {name} ==  acc={m['accuracy']}  macro-F1={m['macro_f1']}")
    print(classification_report(y_te, pred, zero_division=0))
    return m


def main() -> dict:
    df_raw = pd.read_csv(RAW)
    df = clean_dataframe(df_raw)
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    # keep only arrival-time columns + targets in the processed file (no PII, no leakage)
    keep = ["ticket_id", "subject_clean", "description_clean", "text", "text_model", "channel",
            "product", "created_at", "category", "priority"]
    df[keep].to_csv(PROCESSED, index=False)
    print(f"Clean tickets: {len(df):,} (raw {len(df_raw):,})")

    MODELS.mkdir(exist_ok=True)
    X_cols = ["text", "text_model", "channel"]
    meta = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"path": str(RAW.relative_to(ROOT)), "sha256_16": file_sha256(RAW),
                    "rows_raw": len(df_raw), "rows_clean": len(df), "synthetic": True},
        "libraries": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                      "numpy": np.__version__},
        "inputs": X_cols,
    }

    for target, builder in [("category", build_category_pipeline),
                            ("priority", build_priority_pipeline)]:
        X_tr, X_te, y_tr, y_te = split(df, target)
        pipe = builder().fit(X_tr[X_cols], y_tr)
        meta[f"{target}_metrics"] = evaluate(target, pipe, X_te[X_cols], y_te)
        meta[f"{target}_classes"] = list(pipe.classes_)
        # refit on all data for the deployed artefact
        final = builder().fit(df[X_cols], df[target])
        joblib.dump(final, MODELS / f"{target}_pipeline.joblib")

    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved pipelines + metadata to {MODELS}")
    return meta


if __name__ == "__main__":
    main()
