# Viva Questions — Prepared Answers

**Why is ticket classification an NLP problem?**
The information needed to route a ticket is in free-form text written by customers: different wording, typos, abbreviations, multiple issues in one message. The model has to turn unstructured language into a decision, which is the core NLP task of text classification.

**What is tokenization?**
Splitting text into units (tokens) such as words, sub-words or characters, which are then counted or mapped to IDs. Examples here:
- whitespace tokens after normalisation, for TF-IDF
- a word vocabulary with `<pad>`/`<unk>` IDs, for the LSTM
- WordPiece sub-words, for the transformer

**Why should "not" sometimes be preserved?**
Negation flips meaning: "my parcel was delivered" vs "my parcel was **not** delivered". Standard stop-word lists remove "not", so our cleaning keeps all negations, and bigrams such as "not delivered" become strong features.

**What is TF-IDF?**
Term Frequency × Inverse Document Frequency. A word gets a high weight when it is frequent in this ticket but rare across all tickets. So "refund" scores high, while "the" or "please" score low. Each ticket becomes a sparse vector. We use sublinear TF and L2 normalisation.

**What is an n-gram?**
A sequence of *n* consecutive tokens. Unigram: "charged"; bigram: "charged twice"; trigram: "not turn on". Character n-grams (e.g. "pass", "assw") make the model robust to typos like "pasword".

**Why can accuracy be misleading with imbalanced ticket categories?**
If 80% of tickets were Billing, a model that always says "Billing" would score 80% accuracy while never finding a single complaint. In our data the majority baseline gets 20% accuracy but only 0.05 macro-F1.

**What is macro-F1?**
The unweighted mean of the per-class F1 scores (F1 = harmonic mean of precision and recall). Every category counts equally, so poor performance on a small class like Complaint drags the score down.

**What is a confusion matrix?**
A table of true class (rows) vs predicted class (columns). The diagonal holds correct predictions; off-diagonal cells show which categories get confused (e.g. Refund Request ↔ Billing).

**What is an embedding?**
A dense, low-dimensional vector representation of a word or sentence, learned so that similar meanings get nearby vectors. MiniLM, for example, maps a ticket to 384 numbers.

**Why are embeddings useful?**
They capture semantic similarity without shared keywords: "my parcel never showed up" ≈ "package not delivered" (cosine 0.56, while TF-IDF scores 0). That enables semantic search, clustering of recurring problems and better generalisation. They do **not** guarantee correctness: "charged twice" and "delivered twice" are also close.

**What is an LSTM?**
Long Short-Term Memory, a recurrent neural network that reads a sequence token by token. Gates (input, forget, output) control a memory cell, which lets it keep information over longer spans than a plain RNN. We used a bidirectional LSTM with max-pooling.

**What is a transformer?**
A neural architecture based on self-attention: every token attends to every other token in parallel. Pre-trained transformers (BERT, MiniLM) learn language from huge corpora and can then be fine-tuned for classification. They are the backbone of modern LLMs such as Claude.

**What is RAG?**
Retrieval-Augmented Generation. Before generating, the system retrieves relevant passages from a trusted knowledge base and puts them in the prompt, so the model answers from those passages instead of from memory.

**Why should GenAI use a knowledge base for company policies?**
An LLM does not know this company's refund window, escalation rules or delivery times, and may make them up confidently. Grounding the answer in an approved, versioned knowledge base keeps answers correct, consistent and auditable (citations), and lets policies change without retraining.

**What is hallucination?**
When a generative model produces fluent but false or unsupported content, e.g. promising a refund within 24 hours when no such policy exists. Mitigations used here:
- RAG
- strict system prompt
- structured output
- citations
- an offline mode that does not generate free text
- a human reviewing every draft

**How would you protect customer PII?**
- Data minimisation: drop name/e-mail columns.
- Mask PII inside the text before storage, logging or LLM calls.
- Run embeddings locally.
- Send only masked text to external APIs; keep keys in secrets.
- Restrict access and retention of logs.
- Never commit real data.
- In production, add NER-based detection (e.g. Presidio) and audits.

**What is data leakage in ticket classification?**
Using information at training time that would not be available when a new ticket arrives. Examples: the resolution note, resolution time, CSAT, first-response time. Leakage makes offline metrics look excellent but fail in production; in notebook 05 the resolution note alone predicts the category almost perfectly. Other sources: duplicates across train/test, or fitting TF-IDF on all data before splitting.

**How would you monitor model drift?**
Track these weekly and compare them with the training baseline:
- predicted category mix
- confidence distribution / share of low-confidence tickets
- out-of-vocabulary rate and embedding-distance of new tickets
- new clusters
- agent override rate
- a small labelled sample for live accuracy

Alert on significant shifts (e.g. χ² test on category mix, population stability index), then re-label and retrain with `python -m src.train`.
