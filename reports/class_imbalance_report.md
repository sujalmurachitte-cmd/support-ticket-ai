# Class-Imbalance Report

Produced by `notebooks/03_eda.ipynb`.

## Category
| Category | Tickets | Share | Largest/this |
|---|---|---|---|
| Billing | 1,820 | 20.2% | 1.00x |
| Delivery | 1,633 | 18.2% | 1.11x |
| Technical Issue | 1,601 | 17.8% | 1.14x |
| Account Access | 1,522 | 16.9% | 1.20x |
| Refund Request | 1,033 | 11.5% | 1.76x |
| Product Inquiry | 835 | 9.3% | 2.18x |
| Complaint | 547 | 6.1% | 3.33x |

## Priority
| Priority | Tickets | Share |
|---|---|---|
| Low | 1,620 | 18.0% |
| Medium | 3,279 | 36.5% |
| High | 2,800 | 31.1% |
| Critical | 1,292 | 14.4% |

## Why it matters
* The largest category is 3.3x the smallest (Complaint). A model that ignores Complaint could still score high accuracy, yet complaints are exactly the tickets that need fast, careful handling.
* Critical tickets are a minority; missing them is the costliest error.

## Mitigation used
1. **Stratified** train/test split (same class proportions in both).
2. **Macro-F1** as the primary metric (every class counts equally) alongside accuracy; per-class recall is reported.
3. **class_weight='balanced'** in Logistic Regression / Linear SVM / Random Forest; Complement Naive Bayes (designed for imbalanced text).
4. Confusion matrix + error analysis focused on the smallest classes.
5. Low-confidence predictions are sent to manual triage instead of being auto-routed.