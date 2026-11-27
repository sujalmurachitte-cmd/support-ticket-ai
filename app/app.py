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
from src import auth, ingest, mailer  # noqa: E402  (mailer also loads .env)

API_URL = os.getenv("API_URL", "").rstrip("/")
MAX_BULK = 500

st.set_page_config(page_title="Support Ticket Assistant", page_icon=":material/confirmation_number:", layout="wide")

# ------------------------------------------------------------------ styling
LOGO = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M2 9a3 3 0 0 1 0 6v2a2 2 0 0 0 2 2h16a2 2 0 0 0 '
        '2-2v-2a3 3 0 0 1 0-6V7a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2Z"/><path d="M13 5v2"/><path d="M13 11v2"/>'
        '<path d="M13 17v2"/></svg>')
ALERT = ('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
         'stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 '
         '1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>')

st.markdown("""
<style>
.block-container {padding-top: 2.4rem; max-width: 1200px;}
.app-header {display:flex; align-items:center; gap:14px; padding-bottom:20px; margin-bottom:6px;
  border-bottom:1px solid rgba(128,128,128,.18);}
.logo {width:40px; height:40px; border-radius:10px; display:flex; align-items:center; justify-content:center;
  color:#2563eb; background:rgba(37,99,235,.10); flex:none;}
.app-header h1 {font-size:1.45rem; font-weight:650; margin:0; padding:0; letter-spacing:-.01em; line-height:1.2;}
.app-header p {margin:3px 0 0; opacity:.6; font-size:.93rem;}
.kpi {padding:14px 16px; border:1px solid rgba(128,128,128,.2); border-radius:10px; height:100%;}
.kpi .label {font-size:.8rem; opacity:.6;}
.kpi .value {font-size:1.3rem; font-weight:600; margin-top:4px; line-height:1.3;}
.kpi .sub {font-size:.8rem; opacity:.55; margin-top:2px;}
.section {font-size:.75rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; opacity:.55;
  margin:2px 0 8px;}
.pill {display:inline-flex; align-items:center; gap:8px;}
.pill::before {content:""; width:9px; height:9px; border-radius:50%; background:var(--c);}
.p-Critical {--c:#c2410c;} .p-High {--c:#ea8a26;} .p-Medium {--c:#94a3b8;} .p-Low {--c:#16a34a;}
.notice {display:flex; gap:10px; align-items:center; border:1px solid rgba(194,65,12,.35);
  background:rgba(194,65,12,.06); padding:11px 14px; border-radius:10px; margin:4px 0 16px; font-size:.93rem;}
.notice svg {color:#c2410c; flex:none;}
.status {display:flex; align-items:center; gap:9px; font-size:.88rem; margin:6px 0;}
.status .dot {width:8px; height:8px; border-radius:50%; flex:none;}
.dot.on {background:#16a34a;} .dot.off {background:#94a3b8;}
.status code {font-size:.8rem;}
.brand {display:flex; align-items:center; gap:10px; font-weight:650; font-size:1.05rem; margin-bottom:2px;}
.brand .logo {width:32px; height:32px; border-radius:8px;}
.login-head {text-align:center; margin:6vh 0 18px;}
.login-head .logo {width:48px; height:48px; border-radius:12px; margin:0 auto 14px;}
.login-head h2 {font-size:1.3rem; font-weight:650; margin:0; padding:0;}
.login-head p {opacity:.6; margin:4px 0 0; font-size:.93rem;}
</style>
""", unsafe_allow_html=True)

PRIORITY_ORDER = ["Critical", "High", "Medium", "Low"]
PRIORITY_COLORS = ["#c2410c", "#ea8a26", "#94a3b8", "#16a34a"]
ACCENT = "#2563eb"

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


# ------------------------------------------------------------------ sign-in
def login_screen() -> None:
    """Show the sign-in form and stop the script until the user is authenticated."""
    if st.session_state.get("authenticated"):
        return
    throttle = auth.Throttle(st.session_state)
    _, mid, _ = st.columns([1, 1.25, 1])
    with mid:
        st.write("")
        st.markdown(f'<div class="login-head"><span class="logo">{LOGO}</span>'
                    '<h2>Customer Support Ticket Assistant</h2><p>Sign in to continue</p></div>',
                    unsafe_allow_html=True)
        with st.form("login", border=True):
            user = st.text_input("Username", autocomplete="username")
            pw = st.text_input("Password", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch",
                                              icon=":material/login:")
        if submitted:
            wait = throttle.locked_for()
            if wait:
                st.error(f"Too many failed attempts. Try again in {wait} seconds.")
            elif auth.check(user, pw):
                throttle.reset()
                st.session_state.update(authenticated=True, auth_user=user.strip())
                st.rerun()
            else:
                throttle.fail()
                wait = throttle.locked_for()
                st.error(f"Too many failed attempts. Try again in {wait} seconds." if wait
                         else "Incorrect username or password.")
        st.caption("Access is restricted to authorised support staff.")
    st.stop()


login_screen()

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


def section(title: str):
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)


def status(on: bool, text: str):
    st.markdown(f'<div class="status"><span class="dot {"on" if on else "off"}"></span>{text}</div>',
                unsafe_allow_html=True)


def pill(priority: str) -> str:
    return f'<span class="pill p-{priority}">{priority}</span>'


def email_composer(r: dict, key: str, to_default: str, ticket_subject: str, ticket_id: str, name: str = ""):
    """Editable reply + send button. Edits persist in session_state under `key`."""
    with st.container(border=True):
        section("Reply to customer")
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

        label = "Send e-mail" if mailer.is_configured() else "Send (dry run)"
        if st.button(label, type="primary", key=f"{key}_send", icon=":material/send:",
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
        st.markdown(f'<div class="notice">{ALERT}<div><b>Escalate to a team lead</b> · {why}</div></div>',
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
            section("Summary")
            st.write(r["summary"])
        email_composer(r, key, to_default, ticket_subject, ticket_id, name)
    with right:
        with st.container(border=True):
            section("Suggested actions")
            for a in r["action_items"]:
                st.markdown(f"- {a}")
        with st.container(border=True):
            section("Ask the customer for")
            if r["missing_information"]:
                for m in r["missing_information"]:
                    st.markdown(f"- {m}")
            else:
                st.markdown("_Nothing obvious missing._")
        with st.container(border=True):
            section("Knowledge base sources")
            for p in r["kb_passages"]:
                st.markdown(f"**{p['title']}**  \n:gray[{p['source']} · relevance {p['score']:.2f}]")

    if probs:
        with st.expander("Model confidence breakdown"):
            c1, c2 = st.columns(2)
            c1.bar_chart(pd.Series(probs[0], name="probability"), horizontal=True, color=ACCENT)
            c2.bar_chart(pd.Series(probs[1], name="probability"), horizontal=True, color="#64748b")
    with st.expander("Masked ticket text (what the LLM sees)"):
        st.code(r["masked_ticket"], wrap_lines=True)
    st.caption(r["disclaimer"])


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
    st.markdown(f'<div class="brand"><span class="logo">{LOGO}</span>Ticket Assistant</div>',
                unsafe_allow_html=True)
    st.caption("Customer support ticket intelligence")
    u1, u2 = st.columns([3, 2], vertical_alignment="center")
    u1.caption(f"Signed in as **{st.session_state.get('auth_user', '')}**")
    if u2.button("Sign out", icon=":material/logout:", key="logout", width="stretch"):
        for k in ("authenticated", "auth_user"):
            st.session_state.pop(k, None)
        st.rerun()
    mode = st.segmented_control("Assistant mode", ["Auto", "Offline", "Claude"], default="Auto",
                                help="Auto uses Claude when ANTHROPIC_API_KEY is set, otherwise offline templates.")
    use_llm = {"Auto": None, "Offline": False, "Claude": True}.get(mode or "Auto")
    st.divider()
    section("Status")
    status(True, f"Models: {'API' if API_URL else 'loaded in-process'}")
    if not API_URL:
        from src.assistant import llm_available
        status(llm_available(), "Claude: connected" if llm_available() else "Claude: offline templates")
    cfg = mailer.config()
    if mailer.is_configured():
        status(True, "E-mail: connected")
        st.caption(cfg["user"] or cfg["sender"])
        if st.button("Send test e-mail", icon=":material/outgoing_mail:", key="smtp_test", width="stretch"):
            with st.spinner("Sending test e-mail…"):
                rec = mailer.send_test()
            if rec["status"] == "sent":
                st.success(f"Test e-mail sent to {rec['to']}.")
            else:
                st.error(rec["error"] or "Sending failed.")
    else:
        status(False, "E-mail: dry run")
        with st.expander("Enable e-mail sending"):
            st.caption("Missing: " + ", ".join(f"`{m}`" for m in mailer.missing_settings()))
            st.code('SMTP_USER="you@gmail.com"\nSMTP_PASSWORD="abcd efgh ijkl mnop"   # 16-char App Password\n'
                    'SMTP_FROM="Support Team <you@gmail.com>"   # optional', language="toml")
            st.caption("Locally: put these in `.env` and restart. On Streamlit Cloud: app → Settings → Secrets. "
                       "Gmail needs an App Password (Google Account → Security → 2-Step Verification → "
                       "App passwords).")
    st.divider()
    st.caption("Personal data is masked before any text reaches an LLM. Every draft is reviewed by an agent "
               "before it is sent.")

# ------------------------------------------------------------------ header
st.markdown(f"""<div class="app-header"><span class="logo">{LOGO}</span><div>
<h1>Customer Support Ticket Assistant</h1>
<p>Route, prioritise and reply to support tickets, one at a time or in bulk.</p></div></div>""",
            unsafe_allow_html=True)

tab_single, tab_bulk, tab_sent = st.tabs([":material/description: Single ticket", ":material/upload_file: Bulk import",
                                       ":material/outbox: Sent mail"])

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
        go = st.button("Analyze ticket", type="primary", icon=":material/arrow_forward:",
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
            st.download_button("Download Excel template", template_bytes(), "ticket_template.xlsx", icon=":material/download:",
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
        if st.button(f"Analyze {len(tickets)} tickets", type="primary", icon=":material/arrow_forward:"):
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
            st.markdown("#### Batch overview")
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
                st.altair_chart(alt.Chart(cat).mark_bar(cornerRadiusEnd=3, color=ACCENT).encode(
                    x=alt.X("tickets:Q", title=None), y=alt.Y("category:N", sort="-x", title=None),
                    tooltip=["category", "tickets"]).properties(height=240), width="stretch")
            with g2, st.container(border=True):
                st.markdown("**Tickets by priority**")
                pri = table["priority"].value_counts().reindex(PRIORITY_ORDER, fill_value=0)
                pri = pri.rename_axis("priority").reset_index(name="tickets")
                st.altair_chart(alt.Chart(pri).mark_bar(cornerRadiusEnd=3).encode(
                    x=alt.X("tickets:Q", title=None), y=alt.Y("priority:N", sort=PRIORITY_ORDER, title=None),
                    color=alt.Color("priority:N", scale=alt.Scale(domain=PRIORITY_ORDER, range=PRIORITY_COLORS),
                                    legend=None),
                    tooltip=["priority", "tickets"]).properties(height=240), width="stretch")

            st.markdown("#### Results")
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
            st.download_button("Download results (.xlsx)", to_excel(export), "ticket_analysis.xlsx", icon=":material/download:",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

            # ---- bulk send
            chosen = edited[edited["send"]]
            if len(chosen):
                with st.container(border=True):
                    section(f"Send {len(chosen)} selected replies")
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
                    if st.button(f"Send {len(plan)} e-mails", type="primary", icon=":material/send:",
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
            st.markdown("#### Review a ticket")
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
        icon = {"sent": "Sent", "dry_run": "Dry run", "failed": "Failed"}
        df["status"] = df["status"].map(icon).fillna(df["status"])
        st.dataframe(df[["time", "status", "ticket_id", "to", "subject", "error", "body"]], hide_index=True,
                     width="stretch",
                     column_config={"body": st.column_config.TextColumn("Message", width="large")})
