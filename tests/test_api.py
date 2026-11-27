import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.main import app  # noqa: E402
from src.preprocessing import clean_for_model, mask_pii  # noqa: E402

client = TestClient(app)
TICKET = {"subject": "Charged twice", "description": "I was charged twice for order ORD-123456. Fix ASAP!",
          "channel": "Email"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_classify():
    r = client.post("/classify", json=TICKET)
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "Billing"
    assert 0 <= body["confidence"] <= 1
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3


def test_priority():
    r = client.post("/priority", json=TICKET)
    assert r.status_code == 200
    assert r.json()["label"] in {"Low", "Medium", "High", "Critical"}


def test_summarize_and_draft_offline():
    body = {**TICKET, "use_llm": False}
    assert "summary" in client.post("/summarize", json=body).json()
    d = client.post("/draft-response", json=body).json()
    assert d["draft_response"].startswith("Hi there") and d["mode"] == "offline"


def test_validation_errors():
    assert client.post("/classify", json={"subject": "", "description": "hi"}).status_code == 422
    assert client.post("/classify", json={**TICKET, "channel": "Fax"}).status_code == 422


def test_pii_masking():
    t = mask_pii("Hi, this is Priya Sharma, mail priya.s@example.com or call +91 98765 43210, order ORD-998877")
    assert "Priya" not in t and "@" not in t and "98765" not in t and "ORD-998877" not in t


def test_negation_preserved():
    assert "not" in clean_for_model("My parcel was NOT delivered").split()


def test_security_ticket_escalates():
    r = client.post("/analyze", json={"subject": "hacked", "description": "Someone changed my password, my account was hacked",
                                      "use_llm": False}).json()
    assert r["escalate_to_human"] and "security" in r["risk_flags"]
