# Responsible-AI & Privacy Report

## 1. Data
- The dataset is **synthetic** (`data/generate_synthetic_data.py`). No real customer conversations are stored, uploaded or committed. Names, e-mails and phone numbers in it are randomly generated and look realistic only so that masking can be tested.
- `.gitignore` excludes `data/raw/*.csv`, `data/processed/*.csv`, `.env` and `logs/` so ticket exports and keys are not committed.

## 2. PII protection
| Measure | Where |
|---|---|
| E-mails → `[EMAIL]`, phones → `[PHONE]`, card-like numbers → `[NUMBER]`, order ids → `[ORDER_ID]`, self-introduced names → `[NAME]` | `src/preprocessing.py::mask_pii` |
| Masking runs before storage of processed data, embeddings, logging and any LLM call | `clean_dataframe`, `assistant.assist` |
| Case-sensitive name detection so that phrases like "I am **not** receiving" are not destroyed | regression test `tests/test_api.py` |
| PII columns (`customer_name`, `customer_email`) dropped from processed data | `src/train.py`, notebook 02 |
| Decision log stores only masked text previews | `logs/decisions.jsonl` |

Limitations: regex masking is not perfect. Names mentioned without an introduction ("ask Maria about it") and addresses are not detected. A production system should add an NER-based PII detector (e.g. spaCy / Presidio) and periodic audits.

## 3. External models
- Only **masked** ticket text is sent to the LLM (Claude via the Anthropic API). The API key is read from the environment (`ANTHROPIC_API_KEY`) and is never hard-coded.
- Sentence embeddings (MiniLM) run **locally**, so semantic search needs no external service.
- Without an API key the assistant runs in **offline mode** (templates + retrieved policy bullets). This is useful for confidential deployments.

## 4. Hallucination control (grounding)
- Retrieval-augmented generation: the top-3 passages from the approved `knowledge_base/` are passed to the model.
- The system prompt forbids inventing policies, refunds, delivery dates, compensation or account information, and requires that anything not covered be marked "agent must confirm".
- Structured JSON output (summary, actions, missing info, draft, citations) makes the response checkable. Citations show which article was used.
- The draft is shown in an **editable** box; it is never auto-sent.

## 5. Human in the loop & escalation
`escalate_to_human = True` when any of these hold:
- security risk ("hacked", "fraud", unrecognised logins)
- legal / chargeback threat
- public escalation (social media)
- repeated contacts
- predicted priority **Critical**
- category **Complaint**
- category confidence < 0.55

All predictions are labelled *model-generated* with their confidence.

## 6. Fairness & error costs
- Macro-F1 and per-class recall are reported so minority categories (Complaint, Product Inquiry) are not ignored.
- Under-prioritising is costlier than over-prioritising. The rule-based escalation adds a safety net on top of the priority model, and in testing no Critical ticket was predicted as Low (notebook 06).

## 7. Logging & monitoring
- Every assistant decision is logged (timestamp, mode, predictions, confidences, flags, KB sources, masked preview).
- Weekly drift checks are recommended:
  - category mix vs training
  - share of low-confidence predictions
  - out-of-vocabulary rate of new tickets
  - agent override rate (how often agents change the predicted category/priority)
- Retrain with `python -m src.train`; model version, training time and dataset hash are stored in `models/metadata.json`.
