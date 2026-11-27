"""Load saved pipelines and predict category + priority for a new ticket."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import basic_clean, clean_for_model, combine_subject_description

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
LOW_CONFIDENCE = 0.55  # below this, route to manual triage


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    needs_review: bool


def prepare_input(subject: str | None, description: str | None, channel: str | None) -> pd.DataFrame:
    text = combine_subject_description(basic_clean(subject), basic_clean(description))
    return pd.DataFrame([{
        "text": text,
        "text_model": clean_for_model(text),
        "channel": channel or "Web Form",
    }])


class TicketPredictor:
    def __init__(self, models_dir: Path = MODELS):
        self.category_model = joblib.load(models_dir / "category_pipeline.joblib")
        self.priority_model = joblib.load(models_dir / "priority_pipeline.joblib")
        meta_path = models_dir / "metadata.json"
        self.metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    @staticmethod
    def _predict(model, X: pd.DataFrame) -> Prediction:
        proba = model.predict_proba(X)[0]
        classes = list(model.classes_)
        best = int(proba.argmax())
        probs = {c: round(float(p), 4) for c, p in sorted(zip(classes, proba), key=lambda x: -x[1])}
        return Prediction(classes[best], round(float(proba[best]), 4), probs,
                          needs_review=float(proba[best]) < LOW_CONFIDENCE)

    def classify(self, subject: str | None, description: str | None, channel: str | None = None) -> Prediction:
        return self._predict(self.category_model, prepare_input(subject, description, channel))

    def priority(self, subject: str | None, description: str | None, channel: str | None = None) -> Prediction:
        return self._predict(self.priority_model, prepare_input(subject, description, channel))


@lru_cache(maxsize=1)
def get_predictor() -> TicketPredictor:
    return TicketPredictor()
