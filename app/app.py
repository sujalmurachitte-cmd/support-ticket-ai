"""Streamlit agent dashboard.

Run:  streamlit run app/app.py
If API_URL is set (e.g. http://localhost:8000) the app calls the FastAPI service,
otherwise it loads the models in-process.

Tabs
  * Single ticket  - paste one ticket, review the analysis, e-mail the reply
  * Bulk import    - upload Excel / CSV / PDF files, analyse every ticket, send replies
  * Sent mail      - log of every reply sent (or dry-run) from the dashboard
"""
from __future__ import annotations

import io
import os
import sys
from dataclasses import asdict
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_streamlit_secrets() -> None:
    """Streamlit Cloud keeps keys in Settings -> Secrets; expose them like .env values."""
    try:
        items = dict(st.secrets)
    except Exception:  # noqa: BLE001 - no secrets.toml locally is normal
        return
    for k, v in items.items():
        if isinstance(v, (str, int, float)) and str(v).strip():
            os.environ.setdefault(k, str(v))


_load_streamlit_secrets()
from src import ingest, mailer  # noqa: E402  (mailer also loads .env)

API_URL = os.getenv("API_URL", "").rstrip("/")
MAX_BULK = 500

st.set_page_config(page_title="Support Ticket Assistant", page_icon="🎫", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.hero {
  background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
  border-radius: 18px; padding: 26px 32px; color: #fff; margin-bottom: 18px;
  box-shadow: 0 10px 30px rgba(79,70,229,.25);
}
.hero h1 {color:#fff; margin:0; font-size:2rem; font-weight:800; letter-spacing:-.02em;}
.hero p {color:rgba(255,255,255,.88); margin:.35rem 0 0; font-size:1rem;}
.hero .chips {margin-top:14px; display:flex; gap:8px; flex-wrap:wrap;}
.hero .chip {background:rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.3);
  padding:3px 12px; border-radius:999px; font-size:.8rem;}
.kpi {border-radius:14px; padding:16px 18px; border:1px solid rgba(128,128,128,.22);
  background: var(--secondary-background-color);}
.kpi .label {font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; opacity:.7;}
.kpi .value {font-size:1.55rem; font-weight:750; margin-top:2px; line-height:1.25;}
.kpi .sub {font-size:.82rem; opacity:.7; margin-top:2px;}
.pill {display:inline-block; padding:2px 12px; border-radius:999px; font-weight:650; font-size:.95rem;}
.p-Critical {background:#fee2e2; color:#b91c1c;} .p-High {background:#ffedd5; color:#c2410c;}
.p-Medium {background:#fef9c3; color:#a16207;} .p-Low {background:#dcfce7; color:#15803d;}
.escalate {border-left:5px solid #dc2626; background:rgba(220,38,38,.08); padding:12px 16px;
  border-radius:10px; margin:6px 0 14px;}
div[data-testid="stTabs"] button p {font-size:1rem; font-weight:600;}
</style>
""", unsafe_allow_html=True)

PRIORITY_ORDER = ["Critical", "High", "Medium", "Low"]
PRIORITY_COLORS = ["#dc2626", "#ea580c", "#ca8a04", "#16a34a"]

EXAMPLES = {
    "— choose an example —": ("", "", "Email"),
    "Double charge (urgent)": ("Charged twice", "Hi, this is John Smith. I was charged twice for my order ORD-552301, "
                               "$249.99 each time. Please refund the duplicate ASAP! You can reach me at john@example.com", "Email"),
    "Hacked account": ("Account hacked?", "Someone changed my password and I see logins I do not recognise. "
                       "I cannot get into my account. URGENT!", "Chat"),
    "Late delivery": ("Where is my order", "My order ORD-778812 was supposed to arrive 9 days ago and tracking has not updated.", "Web Form"),
    "Firmware bug": ("Watch won't turn on", "The firmware update failed halfway and now the SmartWatch X2 does not turn on.", "Email"),
    "Angry complaint": ("Formal complaint", "Your agent was rude to me and hung up. I have contacted you five times. "
                        "I will post about this on social media.", "Social Media"),
    "Pre-sales question": ("Compatibility", "Is the FitBand Lite compatible with Android phones?", "Chat"),
}


# ------------------------------------------------------------------ backend
@st.cache_resource(show_spinner="First launch: generating synthetic data and training models (~1 min)…")
def _ensure_models() -> None:
    """On a fresh cloud deploy the git-ignored artefacts don't exist yet - build them once."""
    import subprocess
    if all((ROOT / "models" / f).exists() for f in ("category_pipeline.joblib", "priority_pipeline.joblib")):
        return
    if not (ROOT / "data" / "raw" / "support_tickets.csv").exists():
        subprocess.run([sys.executable, "data/generate_synthetic_data.py"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "src.train"], cwd=ROOT, check=True)


if not API_URL:
    _ensure_models()


@st.cache_resource
def _local():
    from src.assistant import assist
    from src.prediction import get_predictor
    get_predictor()
    return assist


def analyze(subject: str, description: str, channel: str, use_llm: bool | None) -> dict:
    if API_URL:
        r = requests.post(f"{API_URL}/analyze", json={"subject": subject, "description": description,
                                                     "channel": channel, "use_llm": use_llm}, timeout=120)
        r.raise_for_status()
        return r.json()
    return asdict(_local()(subject, description, channel, use_llm=use_llm))


def probabilities(subject, description, channel):
    if API_URL:
        body = {"subject": subject, "description": description, "channel": channel}
        c = requests.post(f"{API_URL}/classify", json=body, timeout=30).json()["probabilities"]
        p = requests.post(f"{API_URL}/priority", json=body, timeout=30).json()["probabilities"]
        return c, p
    from src.prediction import get_predictor
    pr = get_predictor()
    return pr.classify(subject, description, channel).probabilities, pr.priority(subject, description, channel).probabilities


def personalise(draft: str, name: str) -> str:
    first = (name or "").strip().split(" ")[0]
    return draft.replace("Hi there,", f"Hi {first},", 1) if first else draft


# ------------------------------------------------------------------ UI helpers
def kpi(col, label: str, value: str, sub: str = ""):
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def pill(priority: str) -> str:
    return f'<span class="pill p-{priority}">{priority}</span>'


def email_composer(r: dict, key: str, to_default: str, ticket_subject: str, ticket_id: str, name: str = ""):
    """Editable reply + send button. Edits persist in session_state under `key`."""
    with st.container(border=True):
        st.markdown("#### ✉️ Reply to customer")
        c1, c2 = st.columns([1, 1])
        to = c1.text_input("To", to_default, key=f"{key}_to", placeholder="customer@example.com")
        subj = c2.text_input("Subject", f"Re: {ticket_subject}" if ticket_subject else "Re: your support request",
                             key=f"{key}_subj")
        body = st.text_area("Message (edit before sending)", personalise(r["draft_response"], name),
                            height=280, key=f"{key}_body")

        problems = []
        if not mailer.valid_address(to):
            problems.append("enter a valid customer e-mail address")
        if mailer.PLACEHOLDER_RE.search(body):
            problems.append("replace masked placeholders like [NAME] / [ORDER_ID] in the message")
        ok_review = True
        if r["escalate_to_human"]:
            ok_review = st.checkbox("I have reviewed this escalated ticket and approve this reply",
                                    key=f"{key}_ack")
        if problems:
            st.caption("To send: " + "; ".join(problems) + ".")

        label = "Send e-mail" if mailer.is_configured() else "Send (dry run — SMTP not configured)"
        if st.button(label, type="primary", key=f"{key}_send", icon="📨",
                     disabled=bool(problems) or not ok_review):
            try:
                rec = mailer.send_reply(to, subj, body, ticket_id=ticket_id)
            except ValueError as e:
                st.error(str(e))
                return
            if rec["status"] == "sent":
                st.success(f"Sent to {to}.")
                st.session_state.setdefault("sent_ids", set()).add(ticket_id)
            elif rec["status"] == "dry_run":
                st.info(f"Dry run: logged, but not sent to {to}. Missing: {', '.join(mailer.missing_settings())} "
                        "(add them to .env, or to Settings → Secrets on Streamlit Cloud).")
            else:
                st.error(f"Sending failed: {rec['error']}")


def analysis_view(r: dict, key: str, to_default: str, ticket_subject: str, ticket_id: str,
                  name: str = "", probs: tuple | None = None):
    if r["escalate_to_human"]:
        why = ", ".join(r["risk_flags"]) if r["risk_flags"] else "critical priority, complaint or low confidence"
        st.markdown(f'<div class="escalate">⚠️ <b>Escalate to a human / team lead</b> · {why}</div>',
                    unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Category", r["category"], f"{r['category_confidence']:.0%} confidence")
    kpi(k2, "Priority", pill(r["priority"]), f"{r['priority_confidence']:.0%} confidence")
    kpi(k3, "Risk flags", str(len(r["risk_flags"])), ", ".join(r["risk_flags"]) or "none")
    kpi(k4, "Assistant", "Claude" if r["mode"] == "claude" else "Offline", "draft generator")
    st.write("")
    for n in r.get("notes", []):
        st.info(n)

    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### 📝 Summary")
            st.write(r["summary"])
        email_composer(r, key, to_default, ticket_subject, ticket_id, name)
    with right:
        with st.container(border=True):
            st.markdown("#### ✅ Suggested actions")
            for a in r["action_items"]:
                st.markdown(f"- {a}")
        with st.container(border=True):
            st.markdown("#### ❓ Ask the customer for")
            if r["missing_information"]:
                for m in r["missing_information"]:
                    st.markdown(f"- {m}")
            else:
                st.markdown("_Nothing obvious missing._")
        with st.container(border=True):
            st.markdown("#### 📚 Knowledge base (RAG)")
            for p in r["kb_passages"]:
                st.markdown(f"- **{p['title']}**  \n  `{p['source']}` · score {p['score']:.2f}")

    if probs:
        with st.expander("Model confidence breakdown"):
            c1, c2 = st.columns(2)
            c1.bar_chart(pd.Series(probs[0], name="probability"), horizontal=True, color="#6366f1")
            c2.bar_chart(pd.Series(probs[1], name="probability"), horizontal=True, color="#db2777")
    with st.expander("Masked ticket text (what the LLM sees)"):
        st.code(r["masked_ticket"], wrap_lines=True)
    st.caption("ℹ️ " + r["disclaimer"])


def to_excel(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


def template_bytes() -> bytes:
    return to_excel(pd.DataFrame([
        {"ticket_id": "T-1001", "customer_name": "Priya Sharma", "customer_email": "priya@example.com",
         "channel": "Email", "subject": "Charged twice",
         "description": "I was charged twice for order ORD-552301. Please refund the duplicate."},
        {"ticket_id": "T-1002", "customer_name": "Alex Lee", "customer_email": "alex@example.com",
         "channel": "Chat", "subject": "Can't log in",
         "description": "My password reset link has expired and I am locked out."},
    ]))


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🎫 Ticket Assistant")
    st.caption("Customer Support Ticket Intelligence")
    mode = st.segmented_control("Assistant mode", ["Auto", "Offline", "Claude"], default="Auto",
                                help="Auto uses Claude when ANTHROPIC_API_KEY is set, otherwise offline templates.")
    use_llm = {"Auto": None, "Offline": False, "Claude": True}.get(mode or "Auto")
    st.divider()
    st.markdown("**Status**")
    st.markdown(f"🧠 Backend: `{'API' if API_URL else 'in-process'}`")
    if not API_URL:
        from src.assistant import llm_available
        st.markdown(f"🤖 Claude key: {'✅ configured' if llm_available() else '— offline mode'}")
    cfg = mailer.config()
    if mailer.is_configured():
        st.markdown(f"📧 Mail: ✅ `{cfg['sender']}` via `{cfg['host']}`")
        if st.button("Send test e-mail to myself", icon="🧪", key="smtp_test"):
            with st.spinner("Sending test e-mail…"):
                rec = mailer.send_test()
            if rec["status"] == "sent":
                st.success(f"Test e-mail sent to {rec['to']}.")
            else:
                st.error(rec["error"] or "Sending failed.")
    else:
        st.markdown("📧 Mail: ⚠️ dry run — missing " + ", ".join(f"`{m}`" for m in mailer.missing_settings()))
        with st.expander("How to enable sending"):
            st.code('SMTP_USER="you@gmail.com"\nSMTP_PASSWORD="abcd efgh ijkl mnop"   # 16-char App Password\n'
                    'SMTP_FROM="Support Team <you@gmail.com>"   # optional', language="toml")
            st.caption("Locally: put these in `.env` in the project root and restart. On Streamlit Cloud: "
                       "app → Settings → Secrets. Gmail needs an App Password (Google Account → Security → "
                       "2-Step Verification → App passwords). Host and port are filled in for Gmail / Outlook / Yahoo.")
    st.divider()
    st.caption("PII is masked before any text reaches an LLM. Every draft must be reviewed by an agent "
               "before it is sent.")

# ------------------------------------------------------------------ header
chips = "".join(f'<span class="chip">{c}</span>' for c in
                ["Category routing", "Priority prediction", "RAG-grounded replies", "Excel · CSV · PDF import",
                 "E-mail delivery"])
st.markdown(f"""<div class="hero"><h1>Customer Support Ticket Assistant</h1>
<p>Classify, prioritise and answer support tickets, one at a time or in bulk.</p>
<div class="chips">{chips}</div></div>""", unsafe_allow_html=True)

tab_single, tab_bulk, tab_sent = st.tabs(["✉️  Single ticket", "📥  Bulk import", "📤  Sent mail"])

# ------------------------------------------------------------------ single ticket
with tab_single:
    with st.container(border=True):
        ex = st.selectbox("Load an example ticket", list(EXAMPLES))
        s0, d0, c0 = EXAMPLES[ex]
        c1, c2, c3 = st.columns([3, 1.2, 2])
        subject = c1.text_input("Subject", s0)
        channel = c2.selectbox("Channel", ingest.CHANNELS, index=ingest.CHANNELS.index(c0))
        description = st.text_area("Ticket description", d0, height=140)
        cust_email = c3.text_input("Customer e-mail", ingest.first_email(subject + " " + description),
                                   placeholder="auto-detected from the ticket")
        go = st.button("Analyze ticket", type="primary", icon="✨",
                       disabled=len((subject + description).strip()) < 5)

    if go:
        with st.spinner("Analyzing..."):
            try:
                r = analyze(subject, description, channel, use_llm)
                probs = probabilities(subject, description, channel)
            except Exception as e:  # noqa: BLE001
                st.error(f"Analysis failed: {e}")
                st.stop()
        n = st.session_state.get("single_n", 0) + 1
        st.session_state.update(single_n=n, single={"r": r, "probs": probs, "subject": subject,
                                                    "email": cust_email})

    s = st.session_state.get("single")
    if s:
        analysis_view(s["r"], f"single{st.session_state['single_n']}", s["email"], s["subject"],
                      ticket_id=f"single-{st.session_state['single_n']}", probs=s["probs"])

# ------------------------------------------------------------------ bulk import
with tab_bulk:
    with st.container(border=True):
        u1, u2 = st.columns([3, 1.3])
        with u1:
            files = st.file_uploader("Upload tickets: Excel (.xlsx), CSV or PDF", type=["xlsx", "csv", "pdf"],
                                     accept_multiple_files=True)
        with u2:
            st.download_button("Download Excel template", template_bytes(), "ticket_template.xlsx", icon="📄",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               width="stretch")
            per_page = st.toggle("PDF: one ticket per page", value=False,
                                 help="Off: each PDF is one ticket. On: every page is a separate ticket.")
        st.caption("Spreadsheet columns are matched automatically: **description** (or message/body), "
                   "subject, customer_email, customer_name, channel, ticket_id. If there is no e-mail column, "
                   "the first address in the ticket text is used.")

    frames, errors = [], []
    for f in files or []:
        try:
            df = ingest.read_upload(f.getvalue(), f.name, pdf_per_page=per_page)
            df.insert(0, "source", f.name)
            frames.append(df)
        except Exception as e:  # noqa: BLE001
            errors.append(f"**{f.name}**: {e}")
    for e in errors:
        st.error(e)

    if frames:
        tickets = pd.concat(frames, ignore_index=True)
        if len(tickets) > MAX_BULK:
            st.warning(f"{len(tickets)} tickets found; only the first {MAX_BULK} will be analysed.")
            tickets = tickets.head(MAX_BULK)
        st.markdown(f"##### {len(tickets)} tickets ready · fix e-mails or text below before analysing")
        tickets = st.data_editor(
            tickets, hide_index=True, width="stretch", num_rows="dynamic", key="bulk_editor",
            column_config={
                "source": st.column_config.TextColumn("File", disabled=True, width="small"),
                "description": st.column_config.TextColumn("Description", width="large"),
                "channel": st.column_config.SelectboxColumn("Channel", options=ingest.CHANNELS),
                "customer_email": st.column_config.TextColumn("Customer e-mail"),
            })
        if st.button(f"Analyze {len(tickets)} tickets", type="primary", icon="⚡"):
            bar = st.progress(0.0, text="Analyzing tickets…")
            results = []
            for i, row in enumerate(tickets.fillna("").to_dict("records")):
                try:
                    res = analyze(row["subject"], row["description"], row["channel"] or "Email", use_llm)
                except Exception as e:  # noqa: BLE001
                    res = {"error": str(e)}
                results.append({"ticket": row, "r": res})
                bar.progress((i + 1) / len(tickets), text=f"Analyzed {i + 1}/{len(tickets)}")
            bar.empty()
            st.session_state["bulk_n"] = st.session_state.get("bulk_n", 0) + 1
            st.session_state["bulk"] = results
    elif not errors:
        st.info("Upload one or more files to get started, or download the template to see the expected format.")

    results = st.session_state.get("bulk")
    if results:
        bn = st.session_state["bulk_n"]
        ok = [x for x in results if "error" not in x["r"]]
        failed = [x for x in results if "error" in x["r"]]
        for x in failed:
            st.error(f"{x['ticket']['ticket_id']}: {x['r']['error']}")

        table = pd.DataFrame([{
            "send": False,
            "ticket_id": x["ticket"]["ticket_id"],
            "customer_email": x["ticket"]["customer_email"],
            "subject": x["ticket"]["subject"],
            "category": x["r"]["category"],
            "cat_conf": x["r"]["category_confidence"],
            "priority": x["r"]["priority"],
            "pri_conf": x["r"]["priority_confidence"],
            "escalate": x["r"]["escalate_to_human"],
            "risk_flags": ", ".join(x["r"]["risk_flags"]),
            "summary": x["r"]["summary"],
        } for x in ok])

        if not table.empty:
            st.divider()
            st.markdown("### 📊 Batch overview")
            k1, k2, k3, k4 = st.columns(4)
            urgent = table["priority"].isin(["Critical", "High"]).sum()
            kpi(k1, "Tickets analysed", str(len(table)), f"{len(failed)} failed" if failed else "all succeeded")
            kpi(k2, "High / Critical", str(urgent), f"{urgent / len(table):.0%} of batch")
            kpi(k3, "Escalations", str(int(table["escalate"].sum())), "need a team lead")
            kpi(k4, "With e-mail", str(int(table["customer_email"].map(mailer.valid_address).sum())),
                "ready to reply")
            st.write("")

            g1, g2 = st.columns(2)
            with g1, st.container(border=True):
                st.markdown("**Tickets by category**")
                cat = table["category"].value_counts().rename_axis("category").reset_index(name="tickets")
                st.altair_chart(alt.Chart(cat).mark_bar(cornerRadiusEnd=4, color="#6366f1").encode(
                    x=alt.X("tickets:Q", title=None), y=alt.Y("category:N", sort="-x", title=None),
                    tooltip=["category", "tickets"]).properties(height=240), width="stretch")
            with g2, st.container(border=True):
                st.markdown("**Tickets by priority**")
                pri = table["priority"].value_counts().reindex(PRIORITY_ORDER, fill_value=0)
                pri = pri.rename_axis("priority").reset_index(name="tickets")
                st.altair_chart(alt.Chart(pri).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X("tickets:Q", title=None), y=alt.Y("priority:N", sort=PRIORITY_ORDER, title=None),
                    color=alt.Color("priority:N", scale=alt.Scale(domain=PRIORITY_ORDER, range=PRIORITY_COLORS),
                                    legend=None),
                    tooltip=["priority", "tickets"]).properties(height=240), width="stretch")

            st.markdown("### 🗂️ Results")
            st.caption("Tick **Send** for the replies you want to e-mail, or click a row's ticket below to review "
                       "and edit its reply first.")
            prio_rank = {p: i for i, p in enumerate(PRIORITY_ORDER)}
            table = table.sort_values("priority", key=lambda s: s.map(prio_rank), kind="stable")
            edited = st.data_editor(
                table, hide_index=True, width="stretch", key=f"bulk_results{bn}",
                disabled=[c for c in table.columns if c != "send"],
                column_config={
                    "send": st.column_config.CheckboxColumn("Send", width="small"),
                    "ticket_id": "Ticket",
                    "customer_email": "E-mail",
                    "cat_conf": st.column_config.ProgressColumn("Cat. conf", min_value=0, max_value=1, format="%.0f%%"),
                    "pri_conf": st.column_config.ProgressColumn("Pri. conf", min_value=0, max_value=1, format="%.0f%%"),
                    "escalate": st.column_config.CheckboxColumn("Escalate"),
                    "summary": st.column_config.TextColumn("Summary", width="large"),
                })

            drafts = {x["ticket"]["ticket_id"]: x["r"]["draft_response"] for x in ok}
            export = table.drop(columns=["send"]).assign(draft_response=table["ticket_id"].map(drafts))
            st.download_button("Download results (.xlsx)", to_excel(export), "ticket_analysis.xlsx", icon="⬇️",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

            # ---- bulk send
            chosen = edited[edited["send"]]
            if len(chosen):
                with st.container(border=True):
                    st.markdown(f"#### 📨 Send {len(chosen)} selected replies")
                    by_id = {x["ticket"]["ticket_id"]: x for x in ok}
                    plan, skipped = [], []
                    for tid in chosen["ticket_id"]:
                        x = by_id[tid]
                        key = f"bulk{bn}_{tid}"
                        to = st.session_state.get(f"{key}_to", x["ticket"]["customer_email"])
                        subj = st.session_state.get(f"{key}_subj", f"Re: {x['ticket']['subject'] or 'your support request'}")
                        body = st.session_state.get(f"{key}_body",
                                                    personalise(x["r"]["draft_response"], x["ticket"]["customer_name"]))
                        if not mailer.valid_address(to):
                            skipped.append(f"{tid}: no valid e-mail")
                        elif mailer.PLACEHOLDER_RE.search(body):
                            skipped.append(f"{tid}: reply has masked placeholders, edit it first")
                        else:
                            plan.append((tid, to, subj, body))
                    if skipped:
                        st.warning("Will be skipped:\n\n" + "\n".join(f"- {s}" for s in skipped))
                    n_esc = int(chosen["escalate"].sum())
                    confirm = st.checkbox(
                        f"I have reviewed these {len(plan)} replies"
                        + (f", including {n_esc} escalated ticket(s)," if n_esc else "")
                        + " and want to send them" + ("" if mailer.is_configured() else " (dry run)"),
                        key=f"bulk{bn}_confirm")
                    if st.button(f"Send {len(plan)} e-mails", type="primary", icon="🚀",
                                 disabled=not plan or not confirm, key=f"bulk{bn}_sendall"):
                        counts = {"sent": 0, "dry_run": 0, "failed": 0}
                        prog = st.progress(0.0)
                        for i, (tid, to, subj, body) in enumerate(plan):
                            try:
                                rec = mailer.send_reply(to, subj, body, ticket_id=tid)
                                counts[rec["status"]] += 1
                            except ValueError:
                                counts["failed"] += 1
                            prog.progress((i + 1) / len(plan))
                        prog.empty()
                        st.success(f"Sent: {counts['sent']} · Dry run: {counts['dry_run']} · Failed: {counts['failed']}"
                                   " · details in the **Sent mail** tab.")

            # ---- per-ticket review
            st.markdown("### 🔍 Review a ticket")
            labels = {f"{row.ticket_id} · {row.priority} · {row.category} · {row.subject[:60]}": row.ticket_id
                      for row in table.itertuples()}
            pick = st.selectbox("Ticket", list(labels), label_visibility="collapsed")
            x = next(x for x in ok if x["ticket"]["ticket_id"] == labels[pick])
            with st.expander("Original ticket", expanded=False):
                st.markdown(f"**{x['ticket']['subject']}**  \n{x['ticket']['description']}")
            analysis_view(x["r"], f"bulk{bn}_{x['ticket']['ticket_id']}", x["ticket"]["customer_email"],
                          x["ticket"]["subject"], x["ticket"]["ticket_id"], name=x["ticket"]["customer_name"])

# ------------------------------------------------------------------ sent mail
with tab_sent:
    log = mailer.read_log()
    if not log:
        st.info("No replies sent yet. Replies you send (or dry-run) from the other tabs appear here.")
    else:
        df = pd.DataFrame(log)
        k1, k2, k3 = st.columns(3)
        kpi(k1, "Sent", str((df["status"] == "sent").sum()))
        kpi(k2, "Dry run", str((df["status"] == "dry_run").sum()), "SMTP not configured")
        kpi(k3, "Failed", str((df["status"] == "failed").sum()))
        st.write("")
        icon = {"sent": "✅ sent", "dry_run": "🧪 dry run", "failed": "❌ failed"}
        df["status"] = df["status"].map(icon).fillna(df["status"])
        st.dataframe(df[["time", "status", "ticket_id", "to", "subject", "error", "body"]], hide_index=True,
                     width="stretch",
                     column_config={"body": st.column_config.TextColumn("Message", width="large")})
