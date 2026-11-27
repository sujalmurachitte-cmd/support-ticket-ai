"""GenAI support assistant with retrieval-augmented generation (RAG).

Flow
----
ticket -> PII masking -> ML category/priority (verified structured info)
       -> retrieve top-k knowledge-base passages (TF-IDF retriever)
       -> LLM (Claude) produces: summary, action items, missing info, draft reply
       -> rule-based escalation + decision log

Responsible-AI guarantees
-------------------------
* Only the PII-MASKED ticket is sent to the external model.
* The model is instructed to use ONLY the retrieved policy passages and to
  never invent refunds, dates, compensation or account details.
* Priority/category from the ML model are labelled as model-generated.
* High-risk tickets (security, legal threats, low confidence) are flagged for a human.
* If no API key is configured, a deterministic offline mode builds the same
  structured output from templates + retrieved passages (no generation).
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import basic_clean, clean_for_model, combine_subject_description, mask_pii

ROOT = Path(__file__).resolve().parents[1]
KB_DIR = ROOT / "knowledge_base"
LOG_PATH = ROOT / "logs" / "decisions.jsonl"
MODEL_ID = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("CLAUDE_EFFORT", "low")  # short, structured task -> low effort keeps latency down

log = logging.getLogger("assistant")

HIGH_RISK_PATTERNS = {
    "security": r"\b(hacked|unauthori[sz]ed|stolen|fraud|someone changed my password|logins i do not recognise)\b",
    "legal": r"\b(lawyer|court|legal action|sue|chargeback)\b",
    "public_escalation": r"\b(social media|twitter|review sites?|post about)\b",
    "repeat_contact": r"\b(\w+ times|again and again|still not|nothing has been done)\b",
}

TEAM_NAMES = {"Billing": "Billing", "Account Access": "Account Security", "Delivery": "Delivery",
              "Technical Issue": "Technical Support", "Refund Request": "Returns & Refunds",
              "Product Inquiry": "Product Specialist", "Complaint": "Customer Relations"}

MISSING_INFO_RULES = {
    "Billing": [("order id", r"\[ORDER_ID\]|order"), ("charge date and amount", r"\$|\d{1,2}/\d{1,2}")],
    "Delivery": [("order id", r"\[ORDER_ID\]")],
    "Refund Request": [("order id", r"\[ORDER_ID\]"), ("return date / tracking number", r"returned .{0,40}\d+ days|tracking")],
    "Technical Issue": [("device model", r"smartwatch|headphones|speaker|laptop|band|cam|charger|console|vacuum|reader"),
                        ("app / firmware version", r"version|v\d"), ("error code", r"\bE\d{3}\b")],
    "Account Access": [("account e-mail (to verify identity)", r"\[EMAIL\]")],
    "Product Inquiry": [("product model", r"smartwatch|headphones|speaker|laptop|band|cam|charger|console|vacuum|reader")],
    "Complaint": [("case reference of previous contacts", r"case|ticket|reference")],
}


# --------------------------------------------------------------------------- RAG
@dataclass
class KBPassage:
    title: str
    category: str
    text: str
    source: str
    score: float = 0.0


class KnowledgeBase:
    """Tiny TF-IDF retriever over markdown files. Swap for a vector DB in production."""

    def __init__(self, kb_dir: Path = KB_DIR):
        self.docs: list[KBPassage] = []
        for p in sorted(kb_dir.glob("*.md")):
            raw = p.read_text()
            title = raw.splitlines()[0].lstrip("# ").strip()
            m = re.search(r"^category:\s*(.+)$", raw, re.M)
            self.docs.append(KBPassage(title, m.group(1).strip() if m else "General", raw, p.name))
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([clean_for_model(d.text) for d in self.docs])

    def search(self, query: str, k: int = 3, category: str | None = None) -> list[KBPassage]:
        sims = cosine_similarity(self.vec.transform([clean_for_model(query)]), self.matrix)[0]
        scored = []
        for d, s in zip(self.docs, sims):
            boost = 0.15 if category and d.category == category else 0.0
            scored.append(KBPassage(**{**asdict(d), "score": round(float(s + boost), 4)}))
        scored.sort(key=lambda d: -d.score)
        return [d for d in scored[:k] if d.score > 0.10]

    def rank_bullets(self, query: str, passages: list[KBPassage], k: int = 3) -> list[str]:
        """Return the k policy bullets (from the retrieved passages) most similar to the query."""
        bullets = [ln.lstrip("- ").strip() for p in passages for ln in p.text.splitlines()
                   if ln.startswith("- ")]
        if not bullets:
            return []
        sims = cosine_similarity(self.vec.transform([clean_for_model(query)]),
                                 self.vec.transform([clean_for_model(b) for b in bullets]))[0]
        return [b for _, b in sorted(zip(sims, bullets), key=lambda x: -x[0])[:k]]


@lru_cache(maxsize=1)
def get_kb() -> KnowledgeBase:
    return KnowledgeBase()


# --------------------------------------------------------------------------- output schema
class AssistantOutput(BaseModel):
    summary: str = Field(description="1-2 sentence neutral summary of the customer's issue")
    action_items: list[str] = Field(description="Concrete next steps for the support agent")
    missing_information: list[str] = Field(description="Information the agent should ask the customer for")
    draft_response: str = Field(description="Professional, empathetic reply to the customer, grounded only in the provided policies")
    policy_citations: list[str] = Field(description="Titles of knowledge-base articles used")


@dataclass
class AssistantResult:
    masked_ticket: str
    category: str
    category_confidence: float
    priority: str
    priority_confidence: float
    summary: str
    action_items: list[str]
    missing_information: list[str]
    draft_response: str
    policy_citations: list[str]
    kb_passages: list[dict]
    risk_flags: list[str]
    escalate_to_human: bool
    mode: str  # "claude" | "offline"
    disclaimer: str = ("Category and priority are model-generated predictions; the draft must be reviewed "
                       "by a support agent before sending.")
    notes: list[str] = field(default_factory=list)


SYSTEM_PROMPT = """You are an assistant for customer-support agents. You help the AGENT, you do not talk to the customer directly.

You receive a support ticket (personal data already masked as [NAME], [EMAIL], [PHONE], [ORDER_ID]), the category and priority predicted by an ML model, and excerpts from the company's approved knowledge base.

Rules:
- Base every statement about company policy, timelines, refunds, compensation or account status ONLY on the knowledge-base excerpts. If the excerpts do not cover something, say the agent must confirm it - never invent it.
- Do not promise refunds, delivery dates, credits or outcomes. Describe what the agent will do and the documented timelines only.
- Keep the masked placeholders as they are; do not guess real names or numbers. Address the customer as "Hi there" unless a name is available.
- The draft reply should be concise (80-160 words), warm and professional, and end with a sign-off from "The Support Team".
- action_items are steps for the agent; missing_information lists what the agent should ask the customer for."""


def _risk_flags(text: str) -> list[str]:
    return [name for name, pat in HIGH_RISK_PATTERNS.items() if re.search(pat, text, re.I)]


def _missing_info(category: str, text: str) -> list[str]:
    return [label for label, pat in MISSING_INFO_RULES.get(category, []) if not re.search(pat, text, re.I)]


def _offline_output(masked: str, category: str, priority: str, passages: list[KBPassage],
                    flags: list[str]) -> AssistantOutput:
    """Deterministic, extractive fallback - nothing is generated beyond templates + KB text."""
    sentences = re.split(r"(?<=[.!?])\s+", masked.strip())
    body = [s for s in sentences if not re.match(r"^(hi|hello|thank|regards|cheers)", s, re.I)]
    summary = f"[{category}] " + " ".join(body[:2])[:300]
    bullets = get_kb().rank_bullets(masked, passages, k=3)
    actions = [f"Follow policy: {b}" for b in bullets] + [f"Review KB article: {p.title}" for p in passages[:2]]
    if flags:
        actions.insert(0, "Escalate to team lead / specialist team (risk flags: " + ", ".join(flags) + ")")
    missing = _missing_info(category, masked)
    ask = (" To help us look into this, could you please share your " + ", ".join(missing) + "?") if missing else ""
    draft = (
        "Hi there,\n\nThank you for contacting us, and I'm sorry for the trouble with this. "
        f"I've logged your request with our {TEAM_NAMES.get(category, category)} team and we are reviewing it now.{ask}\n\n"
        + "We'll update you as soon as we have more information.\n\nBest regards,\nThe Support Team"
    )
    return AssistantOutput(summary=summary, action_items=actions, missing_information=missing,
                           draft_response=draft, policy_citations=[p.title for p in passages])


def _claude_output(masked: str, category: str, cat_conf: float, priority: str, pri_conf: float,
                   channel: str | None, passages: list[KBPassage]) -> AssistantOutput:
    import anthropic  # imported lazily so the offline mode has no hard dependency

    client = anthropic.Anthropic()
    kb = "\n\n".join(f"<article title=\"{p.title}\">\n{p.text}\n</article>" for p in passages) or "(no relevant articles found)"
    user = (
        f"<ticket channel=\"{channel or 'unknown'}\">\n{masked}\n</ticket>\n\n"
        f"<ml_predictions>category={category} (confidence {cat_conf:.0%}), "
        f"priority={priority} (confidence {pri_conf:.0%})</ml_predictions>\n\n"
        f"<knowledge_base>\n{kb}\n</knowledge_base>"
    )
    response = client.beta.messages.parse(
        model=MODEL_ID,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user}],
        output_format=AssistantOutput,
        output_config={"effort": EFFORT},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        raise RuntimeError(f"Claude returned no structured output (stop_reason={response.stop_reason})")
    log.info("claude request_id=%s", getattr(response, "_request_id", None))
    return response.parsed_output


def _log_decision(record: dict) -> None:
    LOG_PATH.parent.mkdir(exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record) + "\n")


def llm_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def assist(subject: str | None, description: str | None, channel: str | None = None,
           use_llm: bool | None = None) -> AssistantResult:
    from src.prediction import get_predictor

    predictor = get_predictor()
    cat = predictor.classify(subject, description, channel)
    pri = predictor.priority(subject, description, channel)

    masked = combine_subject_description(basic_clean(subject), basic_clean(description))  # basic_clean masks PII
    flags = _risk_flags(f"{subject or ''} {description or ''}")
    passages = get_kb().search(masked, k=3, category=cat.label)

    notes: list[str] = []
    use_llm = llm_available() if use_llm is None else use_llm
    mode = "offline"
    out = None
    if use_llm:
        try:
            out = _claude_output(masked, cat.label, cat.confidence, pri.label, pri.confidence, channel, passages)
            mode = "claude"
        except Exception as e:  # never break the agent's workflow because the LLM failed
            log.warning("LLM call failed, using offline mode: %s", e)
            notes.append(f"LLM unavailable ({type(e).__name__}); used offline template mode.")
    if out is None:
        out = _offline_output(masked, cat.label, pri.label, passages, flags)

    escalate = bool(flags) or pri.label == "Critical" or cat.needs_review or cat.label == "Complaint"
    if cat.needs_review:
        notes.append("Low category confidence - please confirm routing manually.")

    result = AssistantResult(
        masked_ticket=masked, category=cat.label, category_confidence=cat.confidence,
        priority=pri.label, priority_confidence=pri.confidence, summary=out.summary,
        action_items=out.action_items, missing_information=out.missing_information,
        draft_response=out.draft_response, policy_citations=out.policy_citations,
        kb_passages=[{"title": p.title, "source": p.source, "score": p.score} for p in passages],
        risk_flags=flags, escalate_to_human=escalate, mode=mode, notes=notes,
    )
    # decision log: masked text only, no raw PII
    _log_decision({
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode,
        "category": cat.label, "category_conf": cat.confidence, "priority": pri.label,
        "priority_conf": pri.confidence, "risk_flags": flags, "escalate": escalate,
        "kb": [p.source for p in passages], "masked_text_preview": mask_pii(masked)[:200],
    })
    return result
