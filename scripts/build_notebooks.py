"""Build notebooks/01..07 from source cells (keeps notebooks reviewable in git).

    python scripts/build_notebooks.py            # write .ipynb files
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""
from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = '''import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 160)
sns.set_theme(style="whitegrid", palette="tab10")
FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
RAW = ROOT / "data" / "raw" / "support_tickets.csv"
PROC = ROOT / "data" / "processed" / "tickets_clean.csv"'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


NOTEBOOKS = {}

# =====================================================================================
NOTEBOOKS["01_data_understanding"] = [
    md("""# 01 · Data Understanding
**Project 11 — Customer Support Ticket Intelligence** · Level 1 (Foundations)

## Step 1 — Business understanding
| Question | Answer for this project |
|---|---|
| What types of tickets arrive? | Billing, Account Access, Delivery, Technical Issue, Refund Request, Product Inquiry, Complaint |
| Who should receive each ticket? | The matching department queue (category = routing target) |
| What makes a ticket urgent? | Security/fraud risk, legal or chargeback threats, explicit urgency ("ASAP", "URGENT"), customer harm (device dead, money taken twice) |
| Which information is available on arrival? | subject, description, channel, created_at, product. **Not** resolution, resolved_at, first_response_minutes, satisfaction |
| Costly mistakes? | Missing a Critical ticket (security/legal) → harm & churn. Mis-routing → delays + re-assignment cost. Small classes (Complaint) being ignored |
| Success measure? | Macro-F1 (works for small categories too), recall on Critical/High priority, % of tickets auto-routed with high confidence |

**Dataset.** No real customer conversations are used. `data/generate_synthetic_data.py` produces a *synthetic* dataset that follows the Kaggle *Customer Support Ticket Dataset* schema and the data dictionary in the project guide; all names, e-mails and phone numbers are fake. It is intentionally messy (HTML, typos, ALL-CAPS, duplicates, missing values, label noise) so the cleaning steps are meaningful."""),
    code(SETUP),
    md("## Step 2 — Load and inspect"),
    code('''df = pd.read_csv(RAW)
print(df.shape)
df.head(3)'''),
    code('''df.dtypes.to_frame("dtype")'''),
    code('''df.info(memory_usage="deep")'''),
    md("### Class counts — targets"),
    code('''for col in ["category", "priority", "channel"]:
    vc = df[col].value_counts()
    print(f"\\n{col}:\\n" + (pd.concat([vc, (vc / len(df) * 100).round(1)], axis=1, keys=["n", "%"])).to_string())'''),
    md("### Missing values"),
    code('''miss = df.isna().sum().to_frame("missing"); miss["%"] = (miss.missing / len(df) * 100).round(2)
miss[miss.missing > 0]'''),
    code('''print("Tickets with empty subject AND description:", (df.subject.isna() & df.description.isna()).sum())
df[df.subject.isna()].head(3)[["ticket_id", "subject", "description", "category"]]'''),
    md("### Text length"),
    code('''df["desc_chars"] = df.description.fillna("").str.len()
df["desc_words"] = df.description.fillna("").str.split().str.len()
df[["desc_chars", "desc_words"]].describe().round(1)'''),
    md("### Duplicate tickets\nTicket IDs are unique, but customers sometimes submit the same ticket twice. We check duplicates on *content*."),
    code('''print("Duplicate ticket_id:", df.ticket_id.duplicated().sum())
content_cols = ["subject", "description", "channel", "created_at"]
dups = df[df.duplicated(subset=content_cols, keep=False)].sort_values(content_cols)
print("Rows that are content duplicates:", df.duplicated(subset=content_cols).sum())
dups.head(4)[["ticket_id"] + content_cols]'''),
    md("### Messiness indicators"),
    code('''d = df.description.fillna("")
checks = {
    "contains HTML tags": d.str.contains(r"<[^>]+>", regex=True),
    "ALL CAPS (>80% upper)": d.apply(lambda t: sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t)) > 0.8),
    "multiple spaces / newlines": d.str.contains(r"\\s{2,}", regex=True),
    "contains e-mail (PII)": d.str.contains(r"[\\w.]+@[\\w.]+", regex=True),
    "contains phone (PII)": d.str.contains(r"\\+?\\d[\\d\\s-]{9,}\\d", regex=True),
    "self-introduced name (PII)": d.str.contains(r"this is [A-Z][a-z]+", regex=True),
}
pd.DataFrame({k: [v.sum(), round(v.mean() * 100, 1)] for k, v in checks.items()}, index=["n", "%"]).T'''),
    md("### Timestamps"),
    code('''df["created_at"] = pd.to_datetime(df.created_at)
print("Range:", df.created_at.min(), "→", df.created_at.max())
print("Unparseable timestamps:", df.created_at.isna().sum())
df.created_at.dt.day_name().value_counts()'''),
    md("### Category × priority × channel at a glance"),
    code('''pd.crosstab(df.category, df.priority, margins=True)'''),
    code('''pd.crosstab(df.category, df.channel, normalize="index").round(2)'''),
    md("""### Column roles & data dictionary
Columns are classified into: **ID**, **PII**, **input (available on arrival)**, **target**, and **post-resolution (leakage)**."""),
    code('''roles = {
 "ticket_id": ("ID", "Unique ticket identifier", "How do we track a ticket?"),
 "customer_name": ("PII - drop", "Customer full name (synthetic)", "Never used as a feature; masked in text"),
 "customer_email": ("PII - drop", "Customer e-mail (synthetic)", "Never used as a feature; masked in text"),
 "subject": ("Input - text", "Ticket subject", "What does the customer mention?"),
 "description": ("Input - text", "Ticket body", "What problem is being reported?"),
 "product": ("Input - categorical", "Product selected in the form", "Which product is affected?"),
 "channel": ("Input - categorical", "Email / Chat / Web Form / Phone / Social Media", "Does channel affect ticket behaviour?"),
 "created_at": ("Input - datetime", "Ticket creation time", "Are there workload patterns?"),
 "category": ("TARGET 1", "Issue category / department", "Which team should receive it?"),
 "priority": ("TARGET 2", "Urgency level Low/Medium/High/Critical", "Which tickets need faster attention?"),
 "status": ("LEAKAGE - post-resolution", "Ticket status (all Closed in export)", "Not known when the ticket arrives"),
 "resolution": ("LEAKAGE - post-resolution", "Agent's resolution note", "Written after the fact; reveals the category"),
 "resolved_at": ("LEAKAGE - post-resolution", "Resolution time", "Future information"),
 "first_response_minutes": ("LEAKAGE - post-resolution", "Time to first agent response", "Depends on the priority that was assigned"),
 "customer_satisfaction": ("LEAKAGE - post-resolution", "CSAT 1-5 after closure", "Future customer action"),
}
dd = pd.DataFrame([{"column": c, "dtype": str(df[c].dtype), "role": r, "meaning": m, "question": q,
                    "missing_%": round(df[c].isna().mean() * 100, 2), "n_unique": df[c].nunique()}
                   for c, (r, m, q) in roles.items()])
dd'''),
    code('''lines = ["# Data Dictionary", "", "Dataset: `data/raw/support_tickets.csv` - **synthetic** "
         "(generated by `data/generate_synthetic_data.py`, seed 42). Schema follows the project guide / Kaggle "
         "Customer Support Ticket Dataset.", "", f"Rows: {len(df):,} · Columns: {df.shape[1] - 2}", "",
         "| Column | Type | Role | Meaning | Student question | Missing % | Unique |", "|---|---|---|---|---|---|---|"]
for _, r in dd.iterrows():
    lines.append(f"| `{r['column']}` | {r['dtype']} | {r['role']} | {r['meaning']} | {r['question']} | {r['missing_%']} | {r['n_unique']} |")
lines += ["", "Derived columns (created in 02/05): `text` (subject + description, cleaned, PII-masked), "
          "`text_model` (lower-cased model text), plus engineered features listed in 05_feature_engineering."]
(ROOT / "reports" / "data_dictionary.md").write_text("\\n".join(lines))
print("wrote reports/data_dictionary.md")'''),
    md("""## Key findings
* ~9.2k tickets, 7 categories, 4 priorities, 5 channels, all of 2024.
* **Imbalanced**: Billing is ~4× larger than Complaint → use macro-F1 and class weights.
* ~4% missing subjects, ~1.5% missing descriptions; ~2% content duplicates.
* Text contains HTML, ALL-CAPS, irregular whitespace and **PII** (names/e-mails/phones) → must be cleaned and masked.
* Five columns are only known after resolution → excluded as inputs (leakage)."""),
]

# =====================================================================================
NOTEBOOKS["02_text_cleaning"] = [
    md("""# 02 · Text Cleaning
Goal: transform raw ticket text into (a) a readable, PII-masked version for agents / LLMs and (b) a normalised version for models — **without destroying meaning**.

All functions live in `src/preprocessing.py` so the exact same cleaning runs in training, the API and the dashboard."""),
    code(SETUP + '''
import inspect
from src import preprocessing as pp
df = pd.read_csv(RAW)
n0 = len(df)'''),
    md("## 1 · Missing text"),
    code('''print("missing subject:", df.subject.isna().sum(), "| missing description:", df.description.isna().sum(),
      "| both:", (df.subject.isna() & df.description.isna()).sum())
# Decision: fill missing subject/description with "" and combine; tickets with no text at all are dropped.'''),
    md("## 2 · Duplicate tickets"),
    code('''dup_mask = df.duplicated(subset=["subject", "description", "channel", "created_at"])
print("content duplicates removed:", dup_mask.sum())'''),
    md("## 3 · HTML / markup and e-mail signatures"),
    code('''ex = df[df.description.fillna("").str.contains("<p>")].description.iloc[0]
print("BEFORE:", ex); print("AFTER :", pp.normalize_whitespace(pp.strip_markup(ex)))'''),
    md("## 4 · Whitespace and case\nCase is kept in the agent-facing text (ALL-CAPS is a useful urgency signal — captured as `upper_ratio` in feature engineering) but lower-cased for the model text."),
    code('''ex = df[df.description.fillna("").str.contains(r"\\s{3,}", regex=True)].description.iloc[0]
print(repr(ex)); print(repr(pp.clean_for_model(ex)))'''),
    md("## 5 · PII masking\nNames, e-mails, phone/card numbers and order IDs are replaced with placeholder tokens **before** text is stored, shown to an LLM or logged."),
    code('''for t in df[df.description.fillna("").str.contains("@")].description.head(3):
    print("RAW   :", t[:160]); print("MASKED:", pp.mask_pii(t)[:160]); print()'''),
    md("## 6 · Punctuation, abbreviations and typos\n* `!` and `?` are counted as features *before* punctuation is removed.\n* Money amounts and error codes are mapped to tokens (`tok_money`, `tok_errcode`) so the model learns the concept, not the specific number.\n* Common chat abbreviations are expanded (`pls`→`please`, `acct`→`account`, `recieved`→`received`)."),
    code('''for t in ["pls refnd my $49.99, acct locked!!", "I get error E404 when syncing?", "parcel not deliverd bcoz u lost it"]:
    print(f"{t!r:50} -> {pp.clean_for_model(t)!r}")'''),
    md("## 7 · Negation is preserved\nRemoving stop-words blindly would delete *not*, flipping the meaning. Our stop-word list explicitly excludes negations."),
    code('''t = "My package was not delivered and I have not received a refund"
print("naive stopword removal  :", " ".join(w for w in t.lower().split() if w not in {"my","was","not","and","i","have","a"}))
print("our clean (stopwords on):", pp.clean_for_model(t, remove_stopwords=True))
print("negations kept:", sorted(pp.NEGATIONS)[:8], "...")'''),
    md("## 8 · Tokenization"),
    code('''print(pp.tokenize("Hi, this is Maria Garcia. The SmartWatch X2 won't connect to bluetooth (error E512)!"))'''),
    md("## 9 · Stop-words — decision\nWe **do not** remove stop-words for TF-IDF models: `sublinear_tf` + `max_df=0.9` already down-weight very common words, and bigrams such as *not delivered*, *charged twice*, *cannot log* need their function words. Stop-word removal is used only for word-frequency EDA."),
    md("## Full pipeline"),
    code('''clean = pp.clean_dataframe(df)
print(f"raw rows {n0:,} → clean rows {len(clean):,}  (removed {n0 - len(clean)})")
clean[["subject", "description", "text", "text_model"]].sample(4, random_state=1)'''),
    code('''PROC.parent.mkdir(parents=True, exist_ok=True)
keep = ["ticket_id", "subject_clean", "description_clean", "text", "text_model", "channel", "product",
        "created_at", "category", "priority"]
clean[keep].to_csv(PROC, index=False)
print("saved", PROC.relative_to(ROOT), "- PII columns and post-resolution columns are NOT included")'''),
    md("### Cleaning report"),
    code('''raw_d = df.description.fillna("")
stats = {
    "Raw rows": n0,
    "Rows with missing subject (filled with '')": int(df.subject.isna().sum()),
    "Rows with missing description (filled with '')": int(df.description.isna().sum()),
    "Rows dropped - no text at all": int((df.subject.isna() & df.description.isna()).sum()),
    "Content duplicates dropped": int(dup_mask.sum()),
    "Rows with HTML removed": int(raw_d.str.contains(r"<[^>]+>", regex=True).sum()),
    "Rows with e-mail masked": int(raw_d.str.contains("@").sum()),
    "Rows with phone masked": int(raw_d.str.contains(r"\\+\\d{2} \\d{5}", regex=True).sum()),
    "Rows with self-introduced name masked": int(raw_d.str.contains(r"this is [A-Z]", regex=True).sum()),
    "Final clean rows": len(clean),
}
rep = ["# Text-Cleaning Report", "", "Produced by `notebooks/02_text_cleaning.ipynb`; code in `src/preprocessing.py`.", "",
       "## What was done", "| Step | Count |", "|---|---|"] + [f"| {k} | {v:,} |" for k, v in stats.items()]
rep += ["", "## Steps and justification",
 "1. **Missing text** - subject/description filled with empty string, combined into one `text` field; tickets without any text dropped (nothing to route).",
 "2. **Duplicates** - identical subject + description + channel + timestamp = double submission; dropped to avoid train/test contamination.",
 "3. **HTML/markup** - tags, HTML entities and mobile signatures (\\"Sent from my iPhone\\") removed.",
 "4. **Whitespace** - runs of spaces/newlines collapsed.",
 "5. **PII masking** - e-mails → `[EMAIL]`, phone/card numbers → `[PHONE]`/`[NUMBER]`, order IDs → `[ORDER_ID]`, self-introduced names → `[NAME]`. Applied before storage, logging and any LLM call.",
 "6. **Case** - preserved in the agent-facing `text` (ALL-CAPS is an urgency signal, captured as a feature); lower-cased in `text_model`.",
 "7. **Punctuation** - `!`/`?` counted as features first, then removed in `text_model`; apostrophes kept (*won't*, *can't*).",
 "8. **Normalisation tokens** - money amounts → `tok_money`, error codes → `tok_errcode`.",
 "9. **Abbreviations / common typos** - small dictionary (`pls`, `acct`, `recieved`, ...). Remaining typos are handled by character n-gram TF-IDF.",
 "10. **Stop-words** - NOT removed for modelling; negations (*not, no, never, won't*) are always preserved because they flip meaning.",
 "11. **Tokenisation** - whitespace tokenisation after normalisation (sufficient for TF-IDF); the LSTM uses its own vocabulary built from the same clean text.",
 "", "## Outputs", "* `data/processed/tickets_clean.csv` - no PII columns, no post-resolution columns."]
(ROOT / "reports" / "text_cleaning_report.md").write_text("\\n".join(rep))
pd.Series(stats)'''),
]

# =====================================================================================
NOTEBOOKS["03_eda"] = [
    md("# 03 · Exploratory Data Analysis\nWhich issues are common, which are rare, and how do category, priority, channel, time and text length relate?"),
    code(SETUP + '''
from collections import Counter
from src.preprocessing import STOPWORDS
df = pd.read_csv(PROC, parse_dates=["created_at"])
df["word_count"] = df.text.str.split().str.len()
df["char_count"] = df.text.str.len()
PRI_ORDER = ["Low", "Medium", "High", "Critical"]
print(df.shape)'''),
    md("## Tickets by category and priority"),
    code('''fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
vc = df.category.value_counts()
sns.barplot(x=vc.values, y=vc.index, ax=ax[0], color="#4C72B0"); ax[0].set_title("Tickets by category")
for i, v in enumerate(vc.values): ax[0].text(v, i, f" {v} ({v/len(df):.0%})", va="center")
pc = df.priority.value_counts().reindex(PRI_ORDER)
sns.barplot(x=pc.index, y=pc.values, ax=ax[1], palette=["#55A868", "#CCB974", "#DD8452", "#C44E52"]); ax[1].set_title("Tickets by priority")
plt.tight_layout(); plt.savefig(FIG / "category_priority_counts.png", dpi=120); plt.show()'''),
    md("## Category imbalance"),
    code('''imb = df.category.value_counts().to_frame("n"); imb["share_%"] = (imb.n / len(df) * 100).round(1)
imb["ratio_to_largest"] = (imb.n.max() / imb.n).round(2)
print("Imbalance ratio (largest / smallest):", round(imb.n.max() / imb.n.min(), 2))
imb'''),
    md("## Ticket volume over time"),
    code('''fig, ax = plt.subplots(2, 1, figsize=(14, 7))
daily = df.set_index("created_at").resample("W").size()
daily.plot(ax=ax[0], color="#4C72B0"); ax[0].set_title("Weekly ticket volume (2024)"); ax[0].set_xlabel("")
monthly_cat = df.groupby([df.created_at.dt.month, "category"]).size().unstack()
monthly_cat.plot(ax=ax[1], marker="o"); ax[1].set_title("Monthly volume by category (note Delivery spike in Nov-Dec)")
ax[1].set_xlabel("month"); ax[1].legend(bbox_to_anchor=(1.01, 1), loc="upper left")
plt.tight_layout(); plt.savefig(FIG / "volume_over_time.png", dpi=120); plt.show()'''),
    code('''fig, ax = plt.subplots(1, 2, figsize=(14, 4))
order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
sns.countplot(x=df.created_at.dt.day_name(), order=order, ax=ax[0], color="#4C72B0"); ax[0].set_title("Tickets by weekday"); ax[0].set_xlabel("")
sns.histplot(df.created_at.dt.hour, bins=24, ax=ax[1]); ax[1].set_title("Tickets by hour of day")
plt.tight_layout(); plt.savefig(FIG / "weekday_hour.png", dpi=120); plt.show()'''),
    md("## Text length by category and by priority"),
    code('''fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
o = df.groupby("category").word_count.mean().sort_values().index
sns.boxplot(data=df, y="category", x="word_count", order=o, ax=ax[0], showfliers=False); ax[0].set_title("Word count by category")
sns.boxplot(data=df, x="priority", y="word_count", order=PRI_ORDER, ax=ax[1], showfliers=False); ax[1].set_title("Ticket length vs priority")
plt.tight_layout(); plt.savefig(FIG / "length_by_category_priority.png", dpi=120); plt.show()
df.groupby("category")[["word_count", "char_count"]].mean().round(1).sort_values("word_count")'''),
    md("## Common words and phrases"),
    code('''def tokens(t): return [w for w in t.split() if w not in STOPWORDS and not w.startswith("tok_") and len(w) > 2]
def ngrams(toks, n): return [" ".join(toks[i:i+n]) for i in range(len(toks) - n + 1)]
uni = Counter(w for t in df.text_model for w in tokens(t))
bi = Counter(g for t in df.text_model for g in ngrams(tokens(t), 2))
pd.DataFrame({"top words": [f"{w} ({c})" for w, c in uni.most_common(15)],
              "top bigrams": [f"{w} ({c})" for w, c in bi.most_common(15)]})'''),
    md("## Word frequency by category"),
    code('''rows = {}
for cat, g in df.groupby("category"):
    c = Counter(w for t in g.text_model for w in tokens(t))
    rows[cat] = [w for w, _ in c.most_common(10)]
pd.DataFrame(rows)'''),
    md("## Channel vs category"),
    code('''ct = pd.crosstab(df.category, df.channel, normalize="index")
plt.figure(figsize=(9, 4.5)); sns.heatmap(ct, annot=True, fmt=".0%", cmap="Blues"); plt.title("Channel mix within each category")
plt.tight_layout(); plt.savefig(FIG / "channel_vs_category.png", dpi=120); plt.show()'''),
    md("## Priority vs category"),
    code('''ct = pd.crosstab(df.category, df.priority, normalize="index")[PRI_ORDER]
plt.figure(figsize=(8, 4.5)); sns.heatmap(ct, annot=True, fmt=".0%", cmap="Reds"); plt.title("Priority mix within each category")
plt.tight_layout(); plt.savefig(FIG / "priority_vs_category.png", dpi=120); plt.show()'''),
    md("## Urgency signals vs priority"),
    code('''df["has_exclaim"] = df.text.str.contains("!")
df["upper_ratio"] = df.text.apply(lambda t: sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t)))
df["urgent_word"] = df.text_model.str.contains(r"\\burgent\\b|as soon as possible|immediately|emergency")
df.groupby("priority")[["has_exclaim", "urgent_word", "upper_ratio"]].mean().reindex(PRI_ORDER).round(3)'''),
    md("### Class-imbalance report"),
    code('''lines = ["# Class-Imbalance Report", "", "Produced by `notebooks/03_eda.ipynb`.", "", "## Category",
         "| Category | Tickets | Share | Largest/this |", "|---|---|---|---|"]
lines += [f"| {c} | {r['n']:,.0f} | {r['share_%']:.1f}% | {r['ratio_to_largest']:.2f}x |" for c, r in imb.iterrows()]
pc2 = df.priority.value_counts().reindex(PRI_ORDER)
lines += ["", "## Priority", "| Priority | Tickets | Share |", "|---|---|---|"]
lines += [f"| {p} | {n:,} | {n/len(df):.1%} |" for p, n in pc2.items()]
lines += ["", "## Why it matters",
 f"* The largest category is {imb.n.max()/imb.n.min():.1f}x the smallest (Complaint). A model that ignores Complaint could still score high accuracy, "
 "yet complaints are exactly the tickets that need fast, careful handling.",
 "* Critical tickets are a minority; missing them is the costliest error.",
 "", "## Mitigation used",
 "1. **Stratified** train/test split (same class proportions in both).",
 "2. **Macro-F1** as the primary metric (every class counts equally) alongside accuracy; per-class recall is reported.",
 "3. **class_weight='balanced'** in Logistic Regression / Linear SVM / Random Forest; Complement Naive Bayes (designed for imbalanced text).",
 "4. Confusion matrix + error analysis focused on the smallest classes.",
 "5. Low-confidence predictions are sent to manual triage instead of being auto-routed."]
(ROOT / "reports" / "class_imbalance_report.md").write_text("\\n".join(lines)); print("wrote reports/class_imbalance_report.md")'''),
    md("""## EDA findings
1. **Billing, Delivery, Account Access and Technical Issue** make up ~75% of volume; **Complaint (~6%)** and **Product Inquiry (~9%)** are minority classes.
2. Volume is higher on weekdays and peaks around 13:00; **Delivery spikes in Nov–Dec** (holiday season) → staffing implication.
3. Product Inquiries are mostly *Low* priority; Complaints and Account Access skew to *High/Critical*.
4. Channel mix differs by category (Complaints arrive disproportionately via Social Media/Phone; Product Inquiries via Chat).
5. Urgent words, exclamation marks and ALL-CAPS are much more frequent in High/Critical tickets → useful priority features.
6. Category vocabularies are distinctive (*charged, invoice* vs *password, login* vs *order, delivered*) → TF-IDF should work well for category; priority is harder because it depends on subtle cues."""),
]

# =====================================================================================
NOTEBOOKS["04_statistics"] = [
    md("# 04 · Statistics & Hypothesis Testing\nSignificance level **α = 0.05** for all tests."),
    code(SETUP + '''
from scipy import stats
df = pd.read_csv(PROC, parse_dates=["created_at"])
df["word_count"] = df.text.str.split().str.len()
PRI_ORDER = ["Low", "Medium", "High", "Critical"]
ALPHA = 0.05'''),
    md("""## Test 1 — Does average ticket length differ between priority groups?
* **H0:** the distribution of ticket length (words) is the same for all four priority groups.
* **H1:** at least one priority group has a different length distribution.

Lengths are right-skewed (checked below), so the primary test is the non-parametric **Kruskal–Wallis H-test**; one-way ANOVA is shown for comparison, with Welch's t-test / Mann–Whitney for the pairwise Critical vs Low comparison."""),
    code('''groups = [df.loc[df.priority == p, "word_count"] for p in PRI_ORDER]
print(df.groupby("priority").word_count.agg(["count", "mean", "median", "std"]).reindex(PRI_ORDER).round(2))
print("\\nSkewness:", round(stats.skew(df.word_count), 2), "| Shapiro p (n=500 sample):",
      f"{stats.shapiro(df.word_count.sample(500, random_state=0)).pvalue:.2e}")
H, p_kw = stats.kruskal(*groups); F, p_an = stats.f_oneway(*groups)
print(f"\\nKruskal-Wallis H={H:.2f}, p={p_kw:.3e}")
print(f"One-way ANOVA  F={F:.2f}, p={p_an:.3e}")
u = stats.mannwhitneyu(groups[3], groups[0]); t = stats.ttest_ind(groups[3], groups[0], equal_var=False)
print(f"Critical vs Low: Mann-Whitney p={u.pvalue:.3e}; Welch t p={t.pvalue:.3e}")
# effect size: epsilon-squared for Kruskal-Wallis
eps2 = H / ((len(df) ** 2 - 1) / (len(df) + 1)); print(f"Effect size epsilon^2 = {eps2:.3f}")
print("\\nDecision:", "Reject H0" if p_kw < ALPHA else "Fail to reject H0")'''),
    code('''plt.figure(figsize=(8, 4)); sns.violinplot(data=df, x="priority", y="word_count", order=PRI_ORDER, cut=0)
plt.title("Ticket length by priority"); plt.tight_layout(); plt.savefig(FIG / "test1_length_priority.png", dpi=120); plt.show()'''),
    md("""**Business interpretation.** Higher-priority tickets are *longer*: urgent customers add urgency phrases, legal threats and second issues. The effect is statistically significant but the effect size is modest, so length alone cannot set priority — it is a supporting feature, combined with text content."""),
    md("""## Test 2 — Is ticket category associated with channel?
* **H0:** category and channel are independent.
* **H1:** category and channel are associated.

Two categorical variables → **Chi-square test of independence**, with **Cramér's V** for strength."""),
    code('''ct = pd.crosstab(df.category, df.channel)
chi2, p, dof, expected = stats.chi2_contingency(ct)
n = ct.values.sum(); V = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
print(ct, "\\n")
print(f"chi2={chi2:.1f}, dof={dof}, p={p:.3e}, min expected count={expected.min():.1f}")
print(f"Cramer's V = {V:.3f}")
print("Decision:", "Reject H0" if p < ALPHA else "Fail to reject H0")
resid = (ct - expected) / np.sqrt(expected)
plt.figure(figsize=(8, 4.5)); sns.heatmap(resid, annot=True, fmt=".1f", cmap="coolwarm", center=0)
plt.title("Standardised residuals (positive = more tickets than expected)"); plt.tight_layout()
plt.savefig(FIG / "test2_channel_category_residuals.png", dpi=120); plt.show()'''),
    md("""**Business interpretation.** Channel and category are associated (moderate strength): Complaints are over-represented on **Social Media and Phone**, Product Inquiries on **Chat**, Billing/Refund on **Email**. Practical uses: staff the social-media queue with complaint-handling specialists, and include channel as a (weak) feature in the priority model."""),
    md("""## Test 3 — Does ticket volume differ across time periods?
**3a. Weekday vs weekend daily volume.**
* **H0:** mean daily ticket volume on weekdays = weekends. **H1:** they differ.
* Daily counts per day → **Welch's t-test** (unequal variances) + Mann–Whitney as a robustness check.

**3b. Is volume uniform across months?**
* **H0:** tickets are uniformly distributed over the 12 months (adjusted for days per month). **H1:** not uniform.
* **Chi-square goodness-of-fit.**"""),
    code('''daily = df.set_index("created_at").resample("D").size().to_frame("n")
daily["weekend"] = daily.index.dayofweek >= 5
wk, we = daily.loc[~daily.weekend, "n"], daily.loc[daily.weekend, "n"]
t = stats.ttest_ind(wk, we, equal_var=False); u = stats.mannwhitneyu(wk, we)
print(f"weekday mean={wk.mean():.1f}/day, weekend mean={we.mean():.1f}/day")
print(f"Welch t={t.statistic:.2f}, p={t.pvalue:.3e} | Mann-Whitney p={u.pvalue:.3e}")
print("3a decision:", "Reject H0" if t.pvalue < ALPHA else "Fail to reject H0")

m = df.created_at.dt.month.value_counts().sort_index()
days = pd.Series([31,29,31,30,31,30,31,31,30,31,30,31], index=range(1, 13))
exp = days / days.sum() * m.sum()
chi2, p = stats.chisquare(m, exp)
print(f"\\nMonthly chi-square GOF: chi2={chi2:.1f}, p={p:.3e}")
print("3b decision:", "Reject H0" if p < ALPHA else "Fail to reject H0")
print((m - exp).round(0).rename("observed - expected").to_frame().T)'''),
    md("""**Business interpretation.** Weekends receive significantly fewer tickets per day, and volume is **not uniform across months** — November and December are above expectation because of holiday-season Delivery tickets. Staffing should be planned per weekday and the Delivery queue needs extra capacity in Q4."""),
    md("""## Test 4 (bonus) — Is priority associated with category?"""),
    code('''ct = pd.crosstab(df.category, df.priority)
chi2, p, dof, _ = stats.chi2_contingency(ct); V = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
print(f"chi2={chi2:.1f}, dof={dof}, p={p:.3e}, Cramer's V={V:.3f}")'''),
    md("""## Summary
| # | Question | Test | Result | Business meaning |
|---|---|---|---|---|
| 1 | Length differs by priority? | Kruskal–Wallis (+ANOVA) | Reject H0 — urgent tickets are longer, small effect | Length is a supporting priority feature only |
| 2 | Category associated with channel? | Chi-square independence, Cramér's V | Reject H0 — moderate association | Route social-media complaints to specialists; channel is a feature |
| 3a | Weekday vs weekend volume | Welch t-test / Mann–Whitney | Reject H0 — weekends quieter | Plan staffing by weekday |
| 3b | Volume uniform across months? | Chi-square GOF | Reject H0 — Q4 spike | Add Delivery capacity in Nov–Dec |
| 4 | Priority associated with category? | Chi-square | Reject H0 | Category is informative for priority |"""),
]

# =====================================================================================
NOTEBOOKS["05_feature_engineering"] = [
    md("# 05 · Feature Engineering & Leakage Check\nAll features are computed from information available **when the ticket arrives**. Code: `src/features.py`."),
    code(SETUP + '''
from sklearn.feature_selection import chi2
from sklearn.preprocessing import OneHotEncoder
from src.features import build_feature_frame, make_tfidf, LEAKAGE_COLUMNS, ALLOWED_INPUTS
df = pd.read_csv(PROC, parse_dates=["created_at"])
PRI_ORDER = ["Low", "Medium", "High", "Critical"]'''),
    md("## 1 · Hand-crafted text + time features\ntext length, word count, character count, average word length, `!`/`?` indicators, upper-case ratio, urgency/risk/negative word counts, order-id/money presence, hour, weekday, weekend, business hours, month."),
    code('''feats = build_feature_frame(df)
feats.describe().T.round(2)'''),
    code('''f = pd.concat([feats, df[["priority", "category"]]], axis=1)
f.groupby("priority")[["word_count", "n_exclamation", "upper_ratio", "n_urgency_words", "n_risk_words", "n_negative_words"]].mean().reindex(PRI_ORDER).round(3)'''),
    code('''cols = ["word_count", "char_count", "n_exclamation", "upper_ratio", "n_urgency_words", "n_risk_words", "n_negative_words", "hour", "is_weekend"]
pri_num = df.priority.map({p: i for i, p in enumerate(PRI_ORDER)})
corr = feats[cols].corrwith(pri_num, method="spearman").sort_values()
corr.plot.barh(figsize=(7, 4), title="Spearman correlation with priority (0=Low..3=Critical)"); plt.tight_layout()
plt.savefig(FIG / "feature_priority_correlation.png", dpi=120); plt.show()'''),
    md("## 2 · TF-IDF vectors (unigrams + bigrams)"),
    code('''tfidf = make_tfidf(ngram_range=(1, 2), min_df=2)
X = tfidf.fit_transform(df.text_model)
print("TF-IDF matrix:", X.shape, f"| sparsity {1 - X.nnz / np.prod(X.shape):.4f}")
vocab = np.array(tfidf.get_feature_names_out())
print("bigram share of vocabulary:", round(np.mean([" " in v for v in vocab]), 2))'''),
    md("### Most discriminative n-grams per category (chi-square)"),
    code('''rows = {}
for c in sorted(df.category.unique()):
    s, _ = chi2(X, (df.category == c).astype(int))
    rows[c] = vocab[np.argsort(np.nan_to_num(s))[::-1][:10]]
pd.DataFrame(rows)'''),
    md("### Why n-grams help\nSome bigrams carry meaning that the unigrams do not:"),
    code('''for g in ["charged twice", "not delivered", "cannot log", "not working", "money back", "formal complaint"]:
    if g in tfidf.vocabulary_:
        col = X[:, tfidf.vocabulary_[g]].toarray().ravel() > 0
        print(f"{g!r:20} in {col.sum():4} tickets → top category: {df.category[col].value_counts().index[0]} ({df.category[col].value_counts(normalize=True).iloc[0]:.0%})")'''),
    md("## 3 · Character n-grams (robust to typos)"),
    code('''ctf = make_tfidf(ngram_range=(3, 5), min_df=3, analyzer="char_wb", max_features=40000)
Xc = ctf.fit_transform(df.text_model); print("char n-gram matrix:", Xc.shape)
from sklearn.metrics.pairwise import cosine_similarity
a, b = ["my pasword is not working"], ["my password is not working"]
print("word TF-IDF similarity (typo):", cosine_similarity(tfidf.transform(a), tfidf.transform(b))[0, 0].round(3))
print("char TF-IDF similarity (typo):", cosine_similarity(ctf.transform(a), ctf.transform(b))[0, 0].round(3))'''),
    md("## 4 · Category / channel encoding"),
    code('''ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
ch = pd.DataFrame(ohe.fit_transform(df[["channel"]]), columns=ohe.get_feature_names_out())
print(ch.head(3))
# Targets are label-encoded by scikit-learn internally; priority is ordinal:
print({p: i for i, p in enumerate(PRI_ORDER)})'''),
    md("""## 5 · Leakage check
**Rule:** only information available when the ticket arrives can be an input. To make the danger concrete we train a model using the post-resolution `resolution` note — it looks perfect, but it would be useless in production because the note is written *after* the ticket has been routed and solved."""),
    code('''from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
raw = pd.read_csv(RAW).dropna(subset=["description"])
leaky = make_tfidf().fit_transform(raw.resolution)
print("Category accuracy using ONLY the resolution note (LEAKAGE):",
      cross_val_score(LogisticRegression(max_iter=2000), leaky, raw.category, cv=3).mean().round(3))
fr = raw[["first_response_minutes"]].values
print("Priority accuracy using ONLY first_response_minutes (LEAKAGE):",
      cross_val_score(LogisticRegression(max_iter=2000), np.log1p(fr), raw.priority, cv=3).mean().round(3))'''),
    md("""The resolution note almost perfectly reveals the category (the agent already knew the answer), and response time reveals the priority (agents responded *because of* the priority). Both are excluded.

| Column | Known at arrival? | Used? | Reason |
|---|---|---|---|
| subject, description | ✅ | ✅ | Core NLP input |
| channel | ✅ | ✅ (priority model) | Known at submission |
| created_at | ✅ | ✅ (EDA / time features) | Known at submission |
| product | ✅ | ⚠️ EDA only | Form field, often wrong/unrelated in this export |
| ticket_id | ✅ | ❌ | Identifier, no signal (would memorise) |
| customer_name, customer_email | ✅ | ❌ | PII - masked, never a feature |
| status, resolution, resolved_at | ❌ | ❌ | Post-resolution |
| first_response_minutes | ❌ | ❌ | Caused by assigned priority |
| customer_satisfaction | ❌ | ❌ | Future customer action |

Further safeguards: duplicates removed **before** the split; TF-IDF vocabulary is fitted **inside** the sklearn `Pipeline` so test text never influences the vectoriser; stratified split with a fixed seed. Full checklist: `reports/leakage_checklist.md`."""),
    code('''print("Allowed inputs:", ALLOWED_INPUTS); print("Excluded (leakage):", LEAKAGE_COLUMNS)
feats.assign(category=df.category, priority=df.priority, ticket_id=df.ticket_id).to_csv(ROOT / "data" / "processed" / "engineered_features.csv", index=False)
print("saved data/processed/engineered_features.csv")'''),
    md("Level 1 complete — **no final NLP model is trained in Level 1.**"),
]

# =====================================================================================
NOTEBOOKS["06_nlp_machine_learning"] = [
    md("# 06 · NLP Machine Learning (Level 2)\nInterpretable baselines → TF-IDF classifiers → evaluation → error analysis → priority model → saved pipeline."),
    code(SETUP + '''
import re, time
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from src.features import make_tfidf, HandcraftedFeatures, build_feature_frame
from src.train import build_category_pipeline, build_priority_pipeline
df = pd.read_csv(PROC, parse_dates=["created_at"])
train, test = train_test_split(df, test_size=0.2, stratify=df.category, random_state=42)
print(len(train), len(test))
CATS = sorted(df.category.unique())'''),
    code('''results = []
def evaluate(name, y_true, y_pred, store=results):
    r = {"model": name, "accuracy": accuracy_score(y_true, y_pred),
         "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
         "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
         "macro_f1": f1_score(y_true, y_pred, average="macro"),
         "weighted_f1": f1_score(y_true, y_pred, average="weighted")}
    store.append(r); return r'''),
    md("## Step 1 — Baselines\n### Majority class"),
    code('''dummy = DummyClassifier(strategy="most_frequent").fit(train.text_model, train.category)
evaluate("Majority class", test.category, dummy.predict(test.text_model))'''),
    md("### Keyword / rule baseline\nWhat a support lead might write by hand: first matching keyword list wins."),
    code('''RULES = [("Account Access", r"password|log ?in|locked|2fa|two factor|hacked|sign in"),
         ("Refund Request", r"refund|money back|return"),
         ("Billing", r"charge|invoice|billing|payment|card|bill"),
         ("Delivery", r"deliver|order|package|parcel|tracking|courier|arriv"),
         ("Technical Issue", r"crash|error|bug|firmware|bluetooth|connect|app|battery|screen"),
         ("Complaint", r"complaint|rude|worst|disappointed|terrible"),
         ("Product Inquiry", r"compatible|warranty|difference|stock|\\?")]
def rule_predict(t):
    for cat, pat in RULES:
        if re.search(pat, t): return cat
    return "Billing"
evaluate("Keyword rules", test.category, test.text_model.map(rule_predict))'''),
    md("## Step 2 — TF-IDF models"),
    code('''def tfidf_pipe(clf, **kw): return Pipeline([("tfidf", make_tfidf(**kw)), ("clf", clf)])
models = {
    "TF-IDF + Logistic Regression": tfidf_pipe(LogisticRegression(max_iter=3000, C=5, class_weight="balanced")),
    "TF-IDF + Linear SVM": tfidf_pipe(LinearSVC(C=0.5, class_weight="balanced")),
    "TF-IDF + Multinomial NB": tfidf_pipe(MultinomialNB(alpha=0.1)),
    "TF-IDF + Complement NB": tfidf_pipe(ComplementNB(alpha=0.3)),
    "TF-IDF + One-vs-Rest LR": tfidf_pipe(OneVsRestClassifier(LogisticRegression(max_iter=3000, C=5, class_weight="balanced"))),
    "TF-IDF unigram only + LR": tfidf_pipe(LogisticRegression(max_iter=3000, C=5, class_weight="balanced"), ngram_range=(1, 1)),
}
fitted = {}
for name, m in models.items():
    t0 = time.time(); m.fit(train.text_model, train.category); fitted[name] = m
    r = evaluate(name, test.category, m.predict(test.text_model)); print(f"{name:32} macro-F1={r['macro_f1']:.4f}  ({time.time()-t0:.1f}s)")'''),
    md("### Production candidate: word + character n-grams → calibrated Linear SVM (`src/train.py`)"),
    code('''X_cols = ["text", "text_model", "channel"]
prod_cat = build_category_pipeline().fit(train[X_cols], train.category)
evaluate("Word+char TF-IDF + calibrated SVM (prod)", test.category, prod_cat.predict(test[X_cols]))'''),
    md("### Random Forest on engineered features only (optional comparison)\nShows how much the *words* matter versus generic length/punctuation/time features."),
    code('''Ftr, Fte = build_feature_frame(train), build_feature_frame(test)
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1).fit(Ftr, train.category)
evaluate("Random Forest (engineered features)", test.category, rf.predict(Fte))'''),
    md("## Step 3 — Evaluation"),
    code('''res = pd.DataFrame(results).sort_values("macro_f1", ascending=False).round(4)
res.to_csv(ROOT / "reports" / "category_model_comparison.csv", index=False)
res'''),
    code('''plt.figure(figsize=(9, 4.5))
sns.barplot(data=res, y="model", x="macro_f1", color="#4C72B0"); plt.xlim(0, 1); plt.title("Category models — macro-F1 on held-out test set")
plt.tight_layout(); plt.savefig(FIG / "category_model_comparison.png", dpi=120); plt.show()'''),
    md("### Per-class metrics (production model)"),
    code('''pred = prod_cat.predict(test[X_cols])
print(classification_report(test.category, pred, digits=3))'''),
    md("### Confusion matrix"),
    code('''fig, ax = plt.subplots(figsize=(8, 6.5))
ConfusionMatrixDisplay.from_predictions(test.category, pred, ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
ax.set_title("Category confusion matrix (test)"); plt.tight_layout(); plt.savefig(FIG / "category_confusion_matrix.png", dpi=120); plt.show()'''),
    md("## Step 4 — Error analysis"),
    code('''test = test.assign(pred=pred, correct=pred == test.category)
proba = prod_cat.predict_proba(test[X_cols]); test["confidence"] = proba.max(1)
cm = pd.crosstab(test.category, test.pred)
pairs = [(a, b, cm.loc[a, b]) for a in cm.index for b in cm.columns if a != b and cm.loc[a, b] > 0]
print("Most confused (true → predicted):")
for a, b, n in sorted(pairs, key=lambda x: -x[2])[:6]: print(f"  {a:16} → {b:16} {n}")'''),
    code('''print("Lowest recall categories:")
print(pd.Series(recall_score(test.category, test.pred, average=None, labels=CATS), index=CATS).sort_values().round(3).head(3))'''),
    md("### Inspect actual misclassified tickets"),
    code('''test.loc[~test.correct, ["text", "category", "pred", "confidence"]].sort_values("confidence", ascending=False).head(12)'''),
    md("""Reading the errors, three patterns appear:
1. **Label noise dominates the high-confidence errors.** Many tickets above are unambiguous (e.g. "The tracking page for [ORDER_ID] has not updated… Where is my package?" labelled *Technical Issue*) and the model's prediction is actually correct — the *human tag* is wrong (about 6% of tags in this export are mis-assigned). These cases should be sent back to the labelling team rather than "fixed" in the model.
2. **Multi-issue tickets** — "…the screen flickers. Also, I need to change the delivery address…". Two legitimate categories; the label follows the first issue. A multi-label setup or a "primary issue" guideline would help.
3. **Semantically close categories** — *Refund Request ↔ Billing* (money) and *Complaint ↔ others* (complaints describe an underlying problem); Complaint has the lowest recall."""),
    code('''test["len_bucket"] = pd.qcut(test.text.str.split().str.len(), 3, labels=["short", "medium", "long"])
test["has_typo_or_abbrev"] = test.text.str.contains(r"\\b(?:pls|u|acct|thx|bcoz|recieved|deliverd|pasword|refnd)\\b", case=False)
test["all_caps"] = test.text.apply(lambda t: sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t)) > 0.8)
test["multi_issue"] = test.text.str.contains(r"\\bAlso,", case=False)
summary = pd.concat([test.groupby(c).correct.agg(["mean", "size"]).rename(index=lambda i: f"{c}={i}") for c in ["len_bucket", "has_typo_or_abbrev", "all_caps", "multi_issue"]])
summary.rename(columns={"mean": "accuracy", "size": "n"}).round(3)'''),
    code('''test["conf_bucket"] = pd.cut(test.confidence, [0, .55, .7, .85, 1.0])
cb = test.groupby("conf_bucket", observed=True).correct.agg(["mean", "size"]).rename(columns={"mean": "accuracy", "size": "n"})
cb["share_of_tickets"] = cb.n / cb.n.sum(); cb.round(3)'''),
    md("""**Findings (from the tables above).**
* Length barely matters (short / medium / long accuracy within ~1 point).
* **Abbreviations and typos are the clearest measurable weakness** (~3 points lower accuracy) even with normalisation + character n-grams → expand the abbreviation dictionary or add spelling correction.
* ALL-CAPS and multi-issue tickets are handled about as well as others.
* Over 90% of tickets get confidence > 0.85. Because the remaining errors at high confidence are mostly label noise, confidence is a good signal for **auto-routing**, with < 0.55 sent to manual triage.
* No multilingual text exists in this dataset; in production a language detector should route non-English tickets separately."""),
    md("## Step 5 — Priority prediction (second supervised model)"),
    code('''ptrain, ptest = train_test_split(df, test_size=0.2, stratify=df.priority, random_state=42)
PRI = ["Low", "Medium", "High", "Critical"]
presults = []
pmodels = {
    "Majority class": DummyClassifier(strategy="most_frequent"),
    "TF-IDF + LR": Pipeline([("f", ColumnTransformer([("w", make_tfidf(), "text_model")])), ("c", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
    "Engineered features + RF": Pipeline([("f", ColumnTransformer([("h", HandcraftedFeatures(), "text")])), ("c", RandomForestClassifier(300, class_weight="balanced", random_state=42, n_jobs=-1))]),
    "TF-IDF + features + channel + LR (prod)": build_priority_pipeline(),
}
for name, m in pmodels.items():
    m.fit(ptrain[X_cols], ptrain.priority); p = m.predict(ptest[X_cols])
    r = evaluate(name, ptest.priority, p, store=presults)
    r["recall_critical"] = recall_score(ptest.priority, p, labels=["Critical"], average="macro", zero_division=0)
    r["recall_high_or_critical"] = np.mean(np.isin(p[np.isin(ptest.priority, ["High", "Critical"])], ["High", "Critical"]))
pres = pd.DataFrame(presults).round(4); pres.to_csv(ROOT / "reports" / "priority_model_comparison.csv", index=False); pres'''),
    code('''prod_pri = pmodels["TF-IDF + features + channel + LR (prod)"]; pp_ = prod_pri.predict(ptest[X_cols])
print(classification_report(ptest.priority, pp_, labels=PRI, digits=3))
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ConfusionMatrixDisplay.from_predictions(ptest.priority, pp_, labels=PRI, ax=ax, cmap="Reds", colorbar=False)
ax.set_title("Priority confusion matrix"); plt.tight_layout(); plt.savefig(FIG / "priority_confusion_matrix.png", dpi=120); plt.show()'''),
    code('''off_by = np.abs(pd.Series(pp_).map(PRI.index).values - ptest.priority.map(PRI.index).values)
print("Exact:", (off_by == 0).mean().round(3), "| within one level:", (off_by <= 1).mean().round(3),
      "| Critical predicted as Low:", int(((ptest.priority == "Critical").values & (pp_ == "Low")).sum()))'''),
    md("""Priority is a harder, noisier target than category (the same words can be routine or urgent), but most errors are **one level off** and Critical tickets are almost never predicted Low. Because the cost of under-prioritising is asymmetric, the assistant additionally **escalates** any ticket with security/legal risk keywords regardless of the predicted priority."""),
    md("### Interpretability — top words per category (Logistic Regression coefficients)"),
    code('''lr = fitted["TF-IDF + Logistic Regression"]; vocab = lr.named_steps["tfidf"].get_feature_names_out()
coef = lr.named_steps["clf"].coef_
pd.DataFrame({c: vocab[np.argsort(coef[i])[::-1][:8]] for i, c in enumerate(lr.classes_)})'''),
    md("## Save the vectorizer + model pipelines\n`src/train.py` re-trains both production pipelines on the full clean data and saves them (vectoriser is *inside* the pipeline) together with `models/metadata.json` (dataset hash, library versions, metrics)."),
    code('''from src import train as T
meta = T.main()
print({k: v for k, v in meta.items() if not k.endswith("metrics")})'''),
    code('''import joblib
loaded = joblib.load(ROOT / "models" / "category_pipeline.joblib")
from src.prediction import prepare_input
print(loaded.predict(prepare_input("Cannot log in", "my pasword reset link expired pls help", "Chat")))'''),
]

# =====================================================================================
NOTEBOOKS["07_deep_learning_nlp"] = [
    md("# 07 · Deep Learning NLP & GenAI (Level 3)\nA: sentence embeddings · B: BiLSTM + fine-tuned transformer · comparison with TF-IDF · C: GenAI assistant with RAG · D: responsible AI."),
    code(SETUP + '''
import time, torch, torch.nn as nn
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, adjusted_rand_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from src.features import make_tfidf
torch.manual_seed(42); np.random.seed(42)
df = pd.read_csv(PROC)
train_full, test = train_test_split(df, test_size=0.2, stratify=df.category, random_state=42)   # same split as notebook 06
train, val = train_test_split(train_full, test_size=0.1, stratify=train_full.category, random_state=42)
CATS = sorted(df.category.unique()); c2i = {c: i for i, c in enumerate(CATS)}
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print(len(train), len(val), len(test), DEVICE)
comparison = []'''),
    md("## Part A — Sentence embeddings\n`sentence-transformers/all-MiniLM-L6-v2` (22M params, 384-dim) runs locally, so **no ticket text leaves the machine**. Embeddings are computed on the PII-masked `text`."),
    code('''from sentence_transformers import SentenceTransformer
st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)
t0 = time.time()
E = st_model.encode(df.text.tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
print(E.shape, f"{time.time()-t0:.1f}s")
emb = pd.Series(list(E), index=df.index)'''),
    md("### Semantic similarity vs keyword (TF-IDF) similarity\nParaphrases with **no shared keywords** are where embeddings shine."),
    code('''pairs = [("My parcel never showed up", "The package was not delivered"),
         ("I can't get into my profile", "Login is failing for my account"),
         ("You took money from me two times", "I was charged twice"),
         ("I want my cash returned", "Please process a refund"),
         ("The watch is dead after updating", "Firmware update failed and device won't turn on"),
         ("I was charged twice", "My order was delivered twice")]
tf = make_tfidf(min_df=1).fit(df.text_model)
from src.preprocessing import clean_for_model
rows = []
for a, b in pairs:
    ea, eb = st_model.encode([a, b], normalize_embeddings=True)
    rows.append({"A": a, "B": b, "TF-IDF cosine": cosine_similarity(tf.transform([clean_for_model(a)]), tf.transform([clean_for_model(b)]))[0, 0],
                 "Embedding cosine": float(ea @ eb)})
pd.DataFrame(rows).round(3)'''),
    md("Embeddings score true paraphrases high even with zero word overlap, while TF-IDF gives ~0. The last pair shows the **caveat**: *similar wording ≠ same meaning* — embeddings capture similarity but do not guarantee correctness."),
    md("### Nearest-neighbour ticket search (finding recurring problems)"),
    code('''q = "my money was taken twice from my card"
qv = st_model.encode([q], normalize_embeddings=True)[0]
sims = E @ qv; top = np.argsort(sims)[::-1][:5]
df.iloc[top][["text", "category"]].assign(similarity=sims[top].round(3))'''),
    md("### Clustering similar ticket descriptions"),
    code('''K = 7
km = KMeans(K, n_init=10, random_state=42).fit(E); df["cluster"] = km.labels_
print("Adjusted Rand Index (clusters vs categories):", round(adjusted_rand_score(df.category, df.cluster), 3))
from src.preprocessing import STOPWORDS
def top_terms(texts, n=6):
    c = Counter(w for t in texts for w in t.split() if w not in STOPWORDS and not w.startswith("tok_") and len(w) > 3)
    return ", ".join(w for w, _ in c.most_common(n))
cl = df.groupby("cluster").agg(n=("text", "size"), top_category=("category", lambda s: s.value_counts().index[0]),
                               purity=("category", lambda s: s.value_counts(normalize=True).iloc[0]))
cl["top_terms"] = [top_terms(df.loc[df.cluster == k, "text_model"]) for k in cl.index]
cl.round(2)'''),
    md("Unsupervised clusters line up closely with the human categories (high purity), which confirms that the categories are semantically coherent — and clusters can reveal **recurring problems** (e.g. the firmware-update cluster) without labels."),
    code('''P = PCA(2, random_state=42).fit_transform(E)
plt.figure(figsize=(9, 6.5))
sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=df.category, s=8, alpha=0.6, linewidth=0)
plt.title("Ticket embeddings (PCA 2-D) coloured by category"); plt.legend(markerscale=3, bbox_to_anchor=(1.01, 1), loc="upper left")
plt.tight_layout(); plt.savefig(FIG / "embeddings_pca.png", dpi=120); plt.show()'''),
    md("### Classifier on frozen embeddings"),
    code('''Etr, Ete = np.stack(emb[train_full.index]), np.stack(emb[test.index])
lr_emb = LogisticRegression(max_iter=3000, C=10, class_weight="balanced").fit(Etr, train_full.category)
p = lr_emb.predict(Ete)
comparison.append({"model": "MiniLM embeddings + LR", "accuracy": accuracy_score(test.category, p), "macro_f1": f1_score(test.category, p, average="macro"), "params": "22M frozen + 2.7k"})
comparison[-1]'''),
    md("## Part B — Neural NLP: BiLSTM text classifier (educational)\nTokenisation → vocabulary (min freq 2, `<pad>`=0, `<unk>`=1) → padding/truncation to 64 tokens → trainable embedding (100-d) → bidirectional LSTM → max-pool → linear."),
    code('''MAX_LEN = 64
cnt = Counter(w for t in train.text_model for w in t.split())
itos = ["<pad>", "<unk>"] + [w for w, c in cnt.items() if c >= 2]; stoi = {w: i for i, w in enumerate(itos)}
def encode(t):
    ids = [stoi.get(w, 1) for w in t.split()][:MAX_LEN]
    return ids + [0] * (MAX_LEN - len(ids))
def tensors(d): return torch.tensor([encode(t) for t in d.text_model]), torch.tensor(d.category.map(c2i).values)
Xtr, ytr = tensors(train); Xva, yva = tensors(val); Xte, yte = tensors(test)
print("vocab:", len(itos), "| example:", Xtr[0][:15].tolist())'''),
    code('''class BiLSTM(nn.Module):
    def __init__(self, vocab, n_cls, emb=100, hid=96):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3); self.out = nn.Linear(2 * hid, n_cls)
    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        h = h.masked_fill((x == 0).unsqueeze(-1), -1e4).max(1).values   # max-pool over real tokens
        return self.out(self.drop(h))

def run_epoch(model, X, y, opt=None, bs=64, weight=None):
    train_mode = opt is not None; model.train(train_mode); losses, preds = [], []
    idx = torch.randperm(len(X)) if train_mode else torch.arange(len(X))
    lossf = nn.CrossEntropyLoss(weight=weight)
    for i in range(0, len(X), bs):
        b = idx[i:i+bs]; xb, yb = X[b].to(DEVICE), y[b].to(DEVICE)
        with torch.set_grad_enabled(train_mode):
            logits = model(xb); loss = lossf(logits, yb)
            if train_mode: opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(loss.item()); preds.append(logits.argmax(1).cpu())
    return np.mean(losses), torch.cat(preds)

w = torch.tensor(len(ytr) / (len(CATS) * np.bincount(ytr.numpy())), dtype=torch.float32).to(DEVICE)   # class weights
lstm = BiLSTM(len(itos), len(CATS)).to(DEVICE); opt = torch.optim.Adam(lstm.parameters(), lr=2e-3)
hist, best, best_state = [], 0, None
t0 = time.time()
for ep in range(1, 11):
    tl, _ = run_epoch(lstm, Xtr, ytr, opt, weight=w); vl, vp = run_epoch(lstm, Xva, yva, weight=w)
    vf1 = f1_score(yva, vp, average="macro"); hist.append((ep, tl, vl, vf1))
    if vf1 > best: best, best_state = vf1, {k: v.detach().clone() for k, v in lstm.state_dict().items()}
    print(f"epoch {ep:2}  train_loss={tl:.3f}  val_loss={vl:.3f}  val_macroF1={vf1:.4f}")
print(f"trained in {time.time()-t0:.0f}s; best val macro-F1 {best:.4f} (early-stopping checkpoint)")
lstm.load_state_dict(best_state)'''),
    code('''h = pd.DataFrame(hist, columns=["epoch", "train_loss", "val_loss", "val_macro_f1"]).set_index("epoch")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5)); h[["train_loss", "val_loss"]].plot(ax=ax[0], title="BiLSTM loss"); h.val_macro_f1.plot(ax=ax[1], title="Validation macro-F1")
plt.tight_layout(); plt.savefig(FIG / "lstm_training.png", dpi=120); plt.show()
_, tp = run_epoch(lstm, Xte, yte)
comparison.append({"model": "BiLSTM (trained from scratch)", "accuracy": accuracy_score(yte, tp), "macro_f1": f1_score(yte, tp, average="macro"),
                   "params": f"{sum(p.numel() for p in lstm.parameters())/1e6:.1f}M"})
comparison[-1]'''),
    md("### Optional advanced path — fine-tune a small transformer\nMiniLM encoder + mean pooling + linear head, fine-tuned end-to-end for 2 epochs."),
    code('''from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
class TransformerClf(nn.Module):
    def __init__(self, n):
        super().__init__(); self.enc = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2"); self.head = nn.Linear(384, n)
    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.head((h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True))
def tok_batch(texts): return tok(list(texts), padding=True, truncation=True, max_length=96, return_tensors="pt")
tclf = TransformerClf(len(CATS)).to(DEVICE); opt = torch.optim.AdamW(tclf.parameters(), lr=4e-5, weight_decay=0.01)
ytr_t = torch.tensor(train.category.map(c2i).values); texts_tr = train.text.values
t0 = time.time()
for ep in range(2):
    tclf.train(); perm = np.random.permutation(len(texts_tr))
    for i in range(0, len(perm), 32):
        b = perm[i:i+32]; enc = tok_batch(texts_tr[b])
        loss = nn.functional.cross_entropy(tclf(enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)), ytr_t[b].to(DEVICE))
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"epoch {ep+1} done, last loss {loss.item():.3f}, {time.time()-t0:.0f}s")
@torch.no_grad()
def tpredict(texts):
    tclf.eval(); out = []
    for i in range(0, len(texts), 128):
        enc = tok_batch(texts[i:i+128]); out.append(tclf(enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)).argmax(1).cpu())
    return torch.cat(out).numpy()
tp = tpredict(test.text.values)
comparison.append({"model": "Fine-tuned MiniLM transformer", "accuracy": accuracy_score(yte, tp), "macro_f1": f1_score(yte, tp, average="macro"), "params": "22M fine-tuned"})
comparison[-1]'''),
    md("## TF-IDF vs neural comparison (same test split as notebook 06)"),
    code('''ml = pd.read_csv(ROOT / "reports" / "category_model_comparison.csv")
for name in ["Word+char TF-IDF + calibrated SVM (prod)", "TF-IDF + Logistic Regression", "Keyword rules", "Majority class"]:
    r = ml[ml.model == name].iloc[0]; comparison.append({"model": name, "accuracy": r.accuracy, "macro_f1": r.macro_f1, "params": "sparse"})
cmp = pd.DataFrame(comparison).sort_values("macro_f1", ascending=False).round(4)
cmp.to_csv(ROOT / "reports" / "ml_vs_dl_comparison.csv", index=False); cmp'''),
    code('''plt.figure(figsize=(9, 4)); sns.barplot(data=cmp, y="model", x="macro_f1", color="#55A868"); plt.xlim(0, 1)
plt.title("ML vs DL — category macro-F1"); plt.tight_layout(); plt.savefig(FIG / "ml_vs_dl.png", dpi=120); plt.show()'''),
    md("""**Interpretation.** The TF-IDF SVM, the BiLSTM and the fine-tuned transformer reach the *same* test score (≈94.4% accuracy). This is the **label-noise ceiling**: about 6% of the human tags are wrong (see notebook 06 error analysis), so once a model gets every correctly-labelled ticket right, the remaining "errors" are tickets whose label is wrong. More model capacity cannot beat that ceiling; only better labels can. Frozen embeddings + LR are slightly below it.

Neural models would matter more with paraphrases and vocabulary not seen in training, but they cost far more compute, are slower to serve and are harder to explain. **Decision:** deploy the TF-IDF + calibrated SVM pipeline (fast, interpretable, calibrated probabilities). Use embeddings for *semantic search and recurring-issue clustering*, and keep the fine-tuned transformer as the upgrade path if drift in customer language lowers TF-IDF performance."""),
    md("""## Part C — GenAI support assistant (RAG)
`src/assistant.py`:
1. PII masking (`[NAME]`, `[EMAIL]`, `[PHONE]`, `[ORDER_ID]`).
2. ML predictions (category + priority + confidence) = **verified structured information**.
3. Retrieval of top-3 passages from the approved knowledge base (`knowledge_base/*.md`, TF-IDF retriever with a category boost).
4. Claude (`claude-opus-5-5`, structured JSON output) produces summary, action items, missing information and a draft reply — instructed to use **only** the retrieved policies and to never promise refunds, dates or compensation.
5. Rule-based escalation (security, legal threat, public escalation, repeat contact, Critical, low confidence) + JSONL decision log.

If `ANTHROPIC_API_KEY` is not set, an **offline mode** produces the same structure from templates and retrieved policy bullets (no free-text generation, therefore no hallucination)."""),
    code('''import dataclasses, json
from src.assistant import assist, get_kb, llm_available, SYSTEM_PROMPT
print("LLM available:", llm_available())
r = assist("Charged twice!!", "Hi, this is Wei Chen. I was charged twice for order ORD-552301, $249.99 each time. "
           "Fix this ASAP or I will file a chargeback. Reach me at wei.chen@example.com / +91 98765 43210", "Email")
print(json.dumps({k: v for k, v in dataclasses.asdict(r).items()}, indent=2)[:2500])'''),
    code('''for subj, body, ch in [("Where is my order", "My parcel ORD-112233 shows delivered but I never received it.", "Chat"),
                       ("Watch dead", "Firmware update failed and now my SmartWatch X2 does not turn on", "Web Form")]:
    r = assist(subj, body, ch)
    print(f"--- {r.category} / {r.priority} / escalate={r.escalate_to_human}\\nSUMMARY: {r.summary}\\nASK FOR: {r.missing_information}\\nKB: {[p['title'] for p in r.kb_passages]}\\n")'''),
    md("### Retrieval quality\nDoes the top-1 retrieved article belong to the ticket's true category?"),
    code('''kb = get_kb(); sample = test.sample(500, random_state=0)
hit = [ (kb.search(t, k=1) or [None])[0] for t in sample.text ]
acc = np.mean([h is not None and h.category == c for h, c in zip(hit, sample.category)])
print(f"Top-1 KB article matches true category (no category hint): {acc:.1%}")'''),
    md("### Prompt sent to Claude (system part)"),
    code('''print(SYSTEM_PROMPT)'''),
    md("""## Part D — Responsible AI
| Risk | Mitigation in this project |
|---|---|
| PII exposure | Regex masking of names, e-mails, phones, card numbers, order IDs before storage, logging, embeddings and LLM calls; PII columns dropped from processed data |
| Confidential tickets sent to external models | Only masked text is sent; embeddings run **locally**; offline mode needs no external API; API key only via environment variable |
| Hallucinated policies / refunds | RAG over an approved KB; system prompt forbids inventing policies, refunds, dates or compensation; structured output; agent must review every draft |
| Over-trust in predictions | Confidence shown; predictions labelled *model-generated*; low-confidence → manual triage |
| Sensitive complaints | Complaints, security, legal-threat and Critical tickets always flagged `escalate_to_human` |
| Accountability | Every decision logged (`logs/decisions.jsonl`, masked text only) |
| Drift | Monitor category mix, confidence distribution and OOV rate weekly; retrain via `python -m src.train` |

Full write-up: `reports/responsible_ai_report.md`."""),
    code('''from src.preprocessing import mask_pii
print(mask_pii("Hi, my name is Fatima Khan, card 4111 1111 1111 1111, phone +44 7700 900123, email fatima.k@example.org, order ORD-445566"))'''),
]


def main():
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, NB_DIR / f"{name}.ipynb")
        print("wrote", name)


if __name__ == "__main__":
    main()
