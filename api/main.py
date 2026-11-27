"""FastAPI service for the Customer Support Ticket Intelligence system.

Run:  uvicorn api.main:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.assistant import assist, get_kb, llm_available  # noqa: E402
from src.prediction import get_predictor  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")



@asynccontextmanager
async def lifespan(_: FastAPI):
    get_predictor()  # load artefacts once at startup
    get_kb()
    log.info("models loaded; llm_available=%s", llm_available())
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Support Ticket Intelligence API",
    version="1.0.0",
    description="Classify, prioritise, summarise and draft responses for customer-support tickets.",
)

Channel = Literal["Email", "Chat", "Web Form", "Phone", "Social Media"]


class TicketIn(BaseModel):
    subject: str = Field("", max_length=300, examples=["Charged twice"])
    description: str = Field(..., max_length=10000,
                             examples=["I was charged twice for order ORD-123456. Please fix this ASAP!"])
    channel: Channel | None = Field(None, examples=["Email"])

    @model_validator(mode="after")
    def non_empty(self):
        if len((self.subject + self.description).strip()) < 5:
            raise ValueError("ticket text is too short (need at least 5 characters)")
        return self


class DraftIn(TicketIn):
    use_llm: bool | None = Field(None, description="Force LLM on/off. Default: use Claude if an API key is configured.")


class PredictionOut(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]
    needs_review: bool
    disclaimer: str = "Model-generated prediction - verify before acting."


@app.middleware("http")
async def _log_requests(request: Request, call_next):
    rid = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("rid=%s unhandled error", rid)
        return JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
    ms = (time.perf_counter() - t0) * 1000
    log.info("rid=%s %s %s -> %s (%.0f ms)", rid, request.method, request.url.path, response.status_code, ms)
    response.headers["X-Request-ID"] = rid
    return response


@app.get("/health")
def health():
    meta = get_predictor().metadata
    return {"status": "ok", "model_version": meta.get("model_version"),
            "trained_at": meta.get("trained_at"), "llm_available": llm_available()}


@app.post("/classify", response_model=PredictionOut)
def classify(t: TicketIn):
    return asdict(get_predictor().classify(t.subject, t.description, t.channel))


@app.post("/priority", response_model=PredictionOut)
def priority(t: TicketIn):
    return asdict(get_predictor().priority(t.subject, t.description, t.channel))


@app.post("/summarize")
def summarize(t: DraftIn):
    r = _assist(t)
    return {"summary": r["summary"], "category": r["category"], "priority": r["priority"],
            "risk_flags": r["risk_flags"], "mode": r["mode"]}


@app.post("/draft-response")
def draft_response(t: DraftIn):
    r = _assist(t)
    return {k: r[k] for k in ("draft_response", "action_items", "missing_information",
                              "policy_citations", "escalate_to_human", "mode", "disclaimer")}


@app.post("/analyze")
def analyze(t: DraftIn):
    """Everything at once: category, priority, summary, draft, KB results, escalation."""
    return _assist(t)


def _assist(t: DraftIn) -> dict:
    try:
        return asdict(assist(t.subject, t.description, t.channel, use_llm=t.use_llm))
    except FileNotFoundError as e:
        raise HTTPException(503, f"model artefacts missing: {e}") from e
