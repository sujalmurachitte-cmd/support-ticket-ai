"""
Generate a SYNTHETIC customer-support ticket dataset.

Every ticket, name, e-mail and phone number in this file is randomly generated.
No real customer data is used. The generator deliberately injects the kinds of
messiness found in real ticket exports so that Level 1 cleaning has real work:

  * missing subjects / descriptions
  * exact duplicate tickets (double submissions)
  * HTML markup from web forms / e-mail clients
  * irregular whitespace, ALL-CAPS shouting, typos and abbreviations
  * fake PII (names, e-mails, phone numbers, order ids) inside the text
  * ambiguous tickets and ~6% label noise (agents mis-tagging tickets)
  * class imbalance across categories
  * post-resolution columns (resolution, resolved_at, satisfaction) that MUST NOT
    be used as model inputs -> used for the leakage exercise

Usage:
    python data/generate_synthetic_data.py --n 9000 --seed 42
"""
from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

FIRST = ["Aarav", "Priya", "John", "Maria", "Wei", "Fatima", "Carlos", "Emma", "Liam", "Ananya",
         "Noah", "Sofia", "Rohan", "Olivia", "Yuki", "Ahmed", "Chloe", "Diego", "Isha", "Lucas"]
LAST = ["Sharma", "Patel", "Smith", "Garcia", "Chen", "Khan", "Lopez", "Brown", "Wilson", "Iyer",
        "Kim", "Rossi", "Mehta", "Taylor", "Sato", "Ali", "Martin", "Silva", "Gupta", "Moore"]
PRODUCTS = ["SmartWatch X2", "NoiseCancel Pro headphones", "HomeHub speaker", "UltraBook 14 laptop",
            "FitBand Lite", "4K Action Cam", "Wireless Charger Pad", "Premium subscription",
            "Family plan", "Gaming Console S", "Robot Vacuum V3", "E-Reader Paper"]

# ---------------------------------------------------------------------------
# Category templates: (subjects, description bodies). Placeholders:
#   {product} {order} {amount} {days} {date} {err}
# ---------------------------------------------------------------------------
CATEGORIES = {
    "Billing": {
        "weight": 0.21,
        "subjects": ["Charged twice", "Wrong amount on invoice", "Billing question", "Unexpected charge",
                     "Invoice request", "Payment failed", "Subscription renewal charge", "Card declined"],
        "bodies": [
            "I was charged twice for my {product} order {order}. Please check my statement, the amount was {amount}.",
            "My invoice shows {amount} but the price on the website was lower. Can you explain the difference?",
            "The payment for my subscription failed even though my card is valid. I need my billing updated.",
            "I see an unexpected charge of {amount} on my credit card from your company dated {date}.",
            "Please send me a GST invoice for order {order}, I need it for my company accounts.",
            "My card keeps getting declined at checkout although there is enough balance.",
            "I was billed for the annual plan but I selected monthly billing. Please correct the charge.",
            "Why was I charged a late fee? I paid the invoice on time.",
        ],
    },
    "Account Access": {
        "weight": 0.17,
        "subjects": ["Cannot log in", "Password reset not working", "Account locked", "2FA code not received",
                     "Login issue", "Hacked account?", "Email change request"],
        "bodies": [
            "I cannot log in to my account. It says invalid password even after I reset it.",
            "The password reset link in the email has expired and I am not receiving a new one.",
            "My account has been locked after too many attempts. Please unlock it.",
            "I am not receiving the two factor authentication code by SMS on my phone.",
            "Someone changed my password and I think my account was hacked. I see logins I do not recognise.",
            "I want to change the email address linked to my account but the verification never arrives.",
            "The app logs me out every few minutes and asks me to sign in again.",
        ],
    },
    "Delivery": {
        "weight": 0.19,
        "subjects": ["Where is my order", "Package not delivered", "Late delivery", "Wrong address",
                     "Tracking not updating", "Damaged package", "Order status"],
        "bodies": [
            "My order {order} was supposed to arrive {days} days ago and it still has not been delivered.",
            "The tracking page for {order} has not updated for a week. Where is my package?",
            "The courier marked my {product} as delivered but I never received it.",
            "I need to change the delivery address for order {order} before it ships.",
            "The box arrived crushed and the {product} inside is damaged.",
            "Delivery has been delayed three times now. When will my {product} actually arrive?",
            "Only part of my order arrived, the {product} is missing from the parcel.",
        ],
    },
    "Technical Issue": {
        "weight": 0.18,
        "subjects": ["App crashing", "Device not working", "Error message", "Bug report", "Won't connect",
                     "Firmware update failed", "Sync problem"],
        "bodies": [
            "The {product} keeps crashing whenever I open the companion app. Error code {err}.",
            "My {product} will not connect to bluetooth after the latest firmware update.",
            "I get error {err} when I try to sync my data. I already restarted the device.",
            "The firmware update failed halfway and now the {product} does not turn on.",
            "The app is very slow and freezes on the dashboard screen on android.",
            "Battery on the {product} drains in two hours, this started after the update.",
            "The screen flickers and the touch input does not respond on my {product}.",
        ],
    },
    "Refund Request": {
        "weight": 0.11,
        "subjects": ["Refund request", "Return and refund", "Money back", "Cancel and refund",
                     "Refund not received"],
        "bodies": [
            "I returned the {product} {days} days ago and I still have not received my refund of {amount}.",
            "I would like to return my {product} and get a full refund, it is not what I expected.",
            "Please cancel order {order} and refund the payment to my original card.",
            "You approved my refund but the money is not in my bank account yet.",
            "I want my money back for the {product}, it stopped working within a week.",
        ],
    },
    "Product Inquiry": {
        "weight": 0.09,
        "subjects": ["Question about product", "Compatibility question", "Pre-sales question",
                     "Feature question", "Warranty information"],
        "bodies": [
            "Is the {product} compatible with iPhone and Android phones?",
            "Does the {product} come with an international warranty? I am travelling abroad.",
            "What is the difference between the {product} and the newer model?",
            "Can I use the {product} with my existing Premium subscription?",
            "When will the {product} be back in stock in black colour?",
        ],
    },
    "Complaint": {
        "weight": 0.05,
        "subjects": ["Very disappointed", "Terrible service", "Complaint about agent", "Unacceptable experience",
                     "Formal complaint"],
        "bodies": [
            "This is the worst customer service I have experienced. Nobody replies to my emails.",
            "Your agent was rude to me on the phone and hung up. I want to file a formal complaint.",
            "I have contacted you five times about the same problem and nothing has been done.",
            "I am extremely disappointed with the quality of the {product}, not worth the money.",
            "I will post about this experience on social media if this is not fixed today.",
        ],
    },
}

URGENT_PHRASES = ["URGENT", "asap", "immediately", "as soon as possible", "this is critical",
                  "I need this fixed today", "please help now", "emergency"]
LEGAL_PHRASES = ["I will contact my lawyer", "I will report this to consumer court",
                 "this could be fraud", "I will file a chargeback"]
POLITE = ["Thanks in advance.", "Thank you.", "Regards.", "Appreciate your help.", "Cheers", ""]
ABBREV = {"please": "pls", "you": "u", "because": "bcoz", "account": "acct", "thanks": "thx",
          "received": "recieved", "delivered": "deliverd", "password": "pasword", "refund": "refnd"}

CHANNELS = ["Email", "Chat", "Web Form", "Phone", "Social Media"]
# channel preference by category (rows sum ~1) -> creates a real channel/category association
CHANNEL_PROBS = {
    "Billing":         [0.40, 0.20, 0.25, 0.12, 0.03],
    "Account Access":  [0.25, 0.40, 0.20, 0.12, 0.03],
    "Delivery":        [0.30, 0.30, 0.20, 0.10, 0.10],
    "Technical Issue": [0.30, 0.25, 0.30, 0.12, 0.03],
    "Refund Request":  [0.40, 0.20, 0.30, 0.07, 0.03],
    "Product Inquiry": [0.25, 0.45, 0.20, 0.05, 0.05],
    "Complaint":       [0.30, 0.10, 0.10, 0.20, 0.30],
}
PRIORITIES = ["Low", "Medium", "High", "Critical"]
# base severity level per category (0=Low .. 3=Critical)
BASE_LEVEL = {"Billing": 1.0, "Account Access": 1.3, "Delivery": 1.0, "Technical Issue": 1.0,
              "Refund Request": 0.9, "Product Inquiry": 0.1, "Complaint": 1.7}
HIGH_SEVERITY = ["charged twice", "hacked", "does not turn on", "never received", "damaged",
                 "locked", "not in my bank", "rude", "five times", "drains", "unexpected charge"]
LOW_SEVERITY = ["invoice for order", "is the ", "does the ", "what is the", "when will the",
                "change the email", "too slow", "late fee", "difference"]
RESOLUTIONS = {
    "Billing": "Duplicate charge reversed and confirmation sent.",
    "Account Access": "Account unlocked and password reset link re-issued.",
    "Delivery": "Courier investigation opened; replacement dispatched.",
    "Technical Issue": "Guided customer through factory reset; issue resolved.",
    "Refund Request": "Refund processed to original payment method.",
    "Product Inquiry": "Answered product question with specification sheet.",
    "Complaint": "Escalated to team lead; goodwill voucher issued.",
}


def fake_person(rng: random.Random):
    f, l = rng.choice(FIRST), rng.choice(LAST)
    email = f"{f.lower()}.{l.lower()}{rng.randint(1, 99)}@example.com"
    phone = f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}"
    return f"{f} {l}", email, phone


def fill(t: str, rng: random.Random) -> str:
    return t.format(
        product=rng.choice(PRODUCTS),
        order=f"ORD-{rng.randint(100000, 999999)}",
        amount=f"${rng.randint(9, 899)}.{rng.randint(0, 99):02d}",
        days=rng.randint(2, 21),
        date=f"{rng.randint(1, 28)}/{rng.randint(1, 12)}/2024",
        err=f"E{rng.randint(100, 999)}",
    )


def add_typos(text: str, rng: random.Random, p: float = 0.15) -> str:
    words = text.split()
    for i, w in enumerate(words):
        lw = w.lower().strip(".,!?")
        if lw in ABBREV and rng.random() < 0.5:
            words[i] = ABBREV[lw]
        elif len(w) > 5 and rng.random() < p * 0.2:
            j = rng.randrange(1, len(w) - 1)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def make_ticket(i: int, rng: random.Random, np_rng: np.random.Generator, start: datetime) -> dict:
    cats = list(CATEGORIES)
    cat = np_rng.choice(cats, p=np.array([CATEGORIES[c]["weight"] for c in cats]) / sum(
        CATEGORIES[c]["weight"] for c in cats))
    spec = CATEGORIES[cat]
    subject = rng.choice(spec["subjects"])
    body = fill(rng.choice(spec["bodies"]), rng)

    # ~18% of tickets mention a second issue from another category -> ambiguity
    if rng.random() < 0.18:
        other = rng.choice([c for c in cats if c != cat])
        body += " Also, " + fill(rng.choice(CATEGORIES[other]["bodies"]), rng).lower()

    # --- priority: latent severity score = category base + template severity + cues + noise ---
    level = BASE_LEVEL[cat]
    low_body = body.lower()
    if any(k in low_body for k in HIGH_SEVERITY):
        level += 0.9
    if any(k in low_body for k in LOW_SEVERITY):
        level -= 0.8
    if rng.random() < 0.22:  # urgency language
        body = rng.choice([f"{rng.choice(URGENT_PHRASES).upper()}! ", ""]) + body + " " + \
               rng.choice(URGENT_PHRASES).capitalize() + "!"
        level += 1.1
    if rng.random() < 0.05:  # legal / chargeback threats
        body += " " + rng.choice(LEGAL_PHRASES) + "."
        level += 1.8
    level += np_rng.normal(0, 0.45)
    priority = PRIORITIES[int(np.clip(round(level), 0, 3))]

    body = body + " " + rng.choice(POLITE)

    # --- PII injection (synthetic) ---
    name, email, phone = fake_person(rng)
    if rng.random() < 0.55:
        body = f"Hi, this is {name}. " + body
    if rng.random() < 0.25:
        body += f" You can reach me at {email}"
    if rng.random() < 0.15:
        body += f" or call {phone}"

    # --- messiness ---
    if rng.random() < 0.20:
        body = add_typos(body, rng)
    if rng.random() < 0.10:
        body = f"<p>{body}</p><br/><div>Sent from my iPhone</div>"
    if rng.random() < 0.08:
        body = body.upper()
    if rng.random() < 0.15:
        body = "  " + body.replace(" ", "   ", rng.randint(1, 4)) + "\n\n"
    if rng.random() < 0.05:
        subject = subject.upper()

    # --- label noise: agents occasionally mis-tag a ticket ---
    label = cat
    if rng.random() < 0.06:
        label = rng.choice([c for c in cats if c != cat])

    # --- channel, timestamps (more tickets on weekdays + business hours) ---
    channel = np_rng.choice(CHANNELS, p=CHANNEL_PROBS[cat])
    day_offset = int(np_rng.integers(0, 365))
    created = start + timedelta(days=day_offset)
    if created.weekday() >= 5 and rng.random() < 0.45:  # thin out weekends
        created -= timedelta(days=rng.randint(1, 2))
    hour = int(np.clip(np_rng.normal(13, 4), 0, 23))
    created = created.replace(hour=hour, minute=rng.randint(0, 59), second=rng.randint(0, 59))
    # holiday season spike for Delivery
    if cat == "Delivery" and rng.random() < 0.25:
        created = created.replace(month=rng.choice([11, 12]), day=min(created.day, 30))

    hours_to_resolve = {"Critical": 4, "High": 12, "Medium": 36, "Low": 72}[priority] * rng.uniform(0.3, 2.5)
    resolved_at = created + timedelta(hours=hours_to_resolve)
    csat = int(np.clip(round(np_rng.normal(4.0 if priority in ("Low", "Medium") else 3.2, 1.0)), 1, 5))

    # missing values
    if rng.random() < 0.04:
        subject = None
    if rng.random() < 0.015:
        body = None

    return {
        "ticket_id": f"TCK-{100000 + i}",
        "customer_name": name,
        "customer_email": email,
        "subject": subject,
        "description": body,
        "product": rng.choice(PRODUCTS),
        "channel": channel,
        "created_at": created.strftime("%Y-%m-%d %H:%M:%S"),
        "category": label,
        "priority": priority,
        # ---- post-resolution columns (LEAKAGE - only known after the ticket is closed) ----
        "status": "Closed",
        "resolution": RESOLUTIONS[cat],
        "resolved_at": resolved_at.strftime("%Y-%m-%d %H:%M:%S"),
        "first_response_minutes": round(hours_to_resolve * 60 * rng.uniform(0.05, 0.3), 1),
        "customer_satisfaction": csat,
    }


def main(n: int, seed: int, out: Path) -> pd.DataFrame:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1)
    rows = [make_ticket(i, rng, np_rng, start) for i in range(n)]
    df = pd.DataFrame(rows)
    # ~2% duplicate submissions (same content, new ticket id)
    dups = df.sample(frac=0.02, random_state=seed).copy()
    dups["ticket_id"] = [f"TCK-{900000 + k}" for k in range(len(dups))]
    df = pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} synthetic tickets -> {out}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=9000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "raw" / "support_tickets.csv")
    a = ap.parse_args()
    main(a.n, a.seed, a.out)
