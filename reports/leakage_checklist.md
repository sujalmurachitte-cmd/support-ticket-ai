# Leakage Checklist

**Rule:** only information available *at the moment a ticket arrives* may be used to predict its routing (category) or priority.

## Column audit

| Column | Available at arrival? | Used as model input? | Notes |
|---|---|---|---|
| `subject` | ✅ | ✅ | Cleaned + PII-masked |
| `description` | ✅ | ✅ | Cleaned + PII-masked |
| `channel` | ✅ | ✅ priority model | Known at submission |
| `created_at` | ✅ | EDA / time features only | Not used by the deployed model (weak signal, risk of seasonal over-fit) |
| `product` | ✅ | ❌ | Form field; unreliable in this export |
| `ticket_id` | ✅ | ❌ | Identifier - a model could memorise it |
| `customer_name`, `customer_email` | ✅ | ❌ | PII - dropped from processed data, masked inside text |
| `status` | ❌ | ❌ | Post-resolution |
| `resolution` | ❌ | ❌ | Written by the agent after solving; reveals the category (≈100% accuracy when misused - demonstrated in notebook 05) |
| `resolved_at` | ❌ | ❌ | Future timestamp |
| `first_response_minutes` | ❌ | ❌ | *Caused by* the assigned priority (reverse causality) - demonstrated in notebook 05 |
| `customer_satisfaction` | ❌ | ❌ | Future customer action |

## Process checklist

- [x] Post-resolution columns identified (`src/features.py::LEAKAGE_COLUMNS`) and excluded from `data/processed/tickets_clean.csv`.
- [x] Demonstrated the effect of leakage (notebook 05) so the exclusion is evidence-based.
- [x] Duplicate submissions removed **before** the train/test split (otherwise the same ticket can sit in both sets).
- [x] TF-IDF vocabulary, IDF weights and scalers are fitted **inside** an sklearn `Pipeline`, i.e. on training folds only.
- [x] Stratified split with a fixed seed (42); the test set is used only for final evaluation, and the LSTM uses a separate validation split for early stopping.
- [x] Category is **not** used as an input to the priority model (it is itself a prediction at arrival time).
- [x] PII tokens replaced by placeholders so the model cannot learn customer identity.
- [x] Same preprocessing code (`src/preprocessing.py`) used in training and serving → no train/serve skew.

## Remaining risks

- Temporal leakage: the split is random, not time-based. For production, validate on the most recent month (train on Jan–Oct, test on Nov–Dec) to measure drift.
- Label noise: some labels may be corrected after resolution. If the "category" field is updated post-resolution in a real system, the label used for training should be the *initial routing* label or a re-annotated one.
