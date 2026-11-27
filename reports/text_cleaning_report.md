# Text-Cleaning Report

Produced by `notebooks/02_text_cleaning.ipynb`; code in `src/preprocessing.py`.

## What was done
| Step | Count |
|---|---|
| Raw rows | 9,180 |
| Rows with missing subject (filled with '') | 374 |
| Rows with missing description (filled with '') | 151 |
| Rows dropped - no text at all | 9 |
| Content duplicates dropped | 180 |
| Rows with HTML removed | 890 |
| Rows with e-mail masked | 2,165 |
| Rows with phone masked | 1,288 |
| Rows with self-introduced name masked | 4,083 |
| Final clean rows | 8,991 |

## Steps and justification
1. **Missing text** - subject/description filled with empty string, combined into one `text` field; tickets without any text dropped (nothing to route).
2. **Duplicates** - identical subject + description + channel + timestamp = double submission; dropped to avoid train/test contamination.
3. **HTML/markup** - tags, HTML entities and mobile signatures ("Sent from my iPhone") removed.
4. **Whitespace** - runs of spaces/newlines collapsed.
5. **PII masking** - e-mails → `[EMAIL]`, phone/card numbers → `[PHONE]`/`[NUMBER]`, order IDs → `[ORDER_ID]`, self-introduced names → `[NAME]`. Applied before storage, logging and any LLM call.
6. **Case** - preserved in the agent-facing `text` (ALL-CAPS is an urgency signal, captured as a feature); lower-cased in `text_model`.
7. **Punctuation** - `!`/`?` counted as features first, then removed in `text_model`; apostrophes kept (*won't*, *can't*).
8. **Normalisation tokens** - money amounts → `tok_money`, error codes → `tok_errcode`.
9. **Abbreviations / common typos** - small dictionary (`pls`, `acct`, `recieved`, ...). Remaining typos are handled by character n-gram TF-IDF.
10. **Stop-words** - NOT removed for modelling; negations (*not, no, never, won't*) are always preserved because they flip meaning.
11. **Tokenisation** - whitespace tokenisation after normalisation (sufficient for TF-IDF); the LSTM uses its own vocabulary built from the same clean text.

## Outputs
* `data/processed/tickets_clean.csv` - no PII columns, no post-resolution columns.