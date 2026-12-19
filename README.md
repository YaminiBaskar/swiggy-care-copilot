# Swiggy Care Copilot

## Overview
A single Python repository that predicts refund risk for food-delivery orders, routes care tickets to the right queue, answers care-policy questions from the policy handbook, and combines all three in a tool-using agent with memory, served through a local FastAPI app. All data is synthetic, produced by `src/generate_data.py`; it is not Swiggy's real data.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
brew install libomp            # macOS: needed by XGBoost (training only)
pip install -r requirements.txt
```
The sentence-embedding model all-MiniLM-L6-v2 is downloaded once on first use and runs on the CPU.

## How to reproduce
Run from the repository root, in this order:
```bash
python src/generate_data.py        # data/raw/orders.csv, tickets.csv, policies.md
python -m src.data                 # data/processed/orders_clean.csv
python -m src.features             # data/processed/orders_features.csv
python -m src.report_part_a        # docs/data_audit.md, docs/eda_findings.md
python -m src.segments             # customer segments, orders_model.csv, models/segmenter.pkl
python -m src.train                # models/model_v1.pkl, model_v2.pkl (about 3 minutes)
python -m src.report_part_b        # docs/modelling_report.md, models/model_registry.md
python -m src.train_text           # ticket classifiers, embeddings, models/ticket_router.json
python -m src.report_part_c        # docs/text_report.md
python -m src.report_part_d        # policy store, MIN_SCORE (models/rag_config.json), docs/rag_report.md
python -m src.report_part_e        # 12-turn session, refusals, 8 scenarios, docs/agent_report.md
python -m src.report_part_f        # starts the API, logs requests and timings, docs/api_log.md, README
```
Serve the API yourself with:
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```
Endpoints: `GET /health`, `POST /predict-risk`, `POST /triage`, `POST /ask` (interactive docs at `http://127.0.0.1:8000/docs`).

## Repository layout
```
app.py             FastAPI app (Part F)
data/raw/          generator output, never edited
data/processed/    cleaned and derived files (features, segments, embeddings, policy store, batch scores)
notebooks/         optional exploration (not graded)
src/               all reusable code: data, features, segments, train, predict, text, rag, llm, tools,
                   memory, agent, and one report_part_*.py per Part
models/            serialized models, model_registry.md, results JSON, rag_config.json
prompts/           system_prompt.md for the mock LLM
docs/              Markdown reports for Parts A to F
```

## Versions used
Python 3.14 (macOS 14, Apple Silicon); exact package versions are pinned in requirements.txt (NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, XGBoost 3.4.1, PyTorch 2.15.0, sentence-transformers 6.3.0, FastAPI 0.168.1). Generator output matches the brief's reference counts: 4,080 raw rows, 80 duplicates, 4,000 unique orders, 1,048 customers, 427 refunds (10.675%).

## Results summary

| Part | Model / method | Metric | Value | Source |
|---|---|---|---|---|
| B | Refund risk champion: Tuned random forest | Test ROC AUC | 0.790 | docs/modelling_report.md |
| B | same, at RISK_THRESHOLD 0.2 | Precision / recall / F1 | 0.382 / 0.459 / 0.417 | docs/modelling_report.md |
| B | same | CV average precision | 0.4079 | docs/modelling_report.md |
| B | same | Test cost at threshold | INR 6,465 | docs/modelling_report.md |
| C | TF-IDF + logistic regression | Test macro-F1 | 0.9500 | docs/text_report.md |
| C | MiniLM + PyTorch MLP | Test macro-F1 | 0.9778 | docs/text_report.md |
| D | Semantic retrieval, section chunks | hit@1 / hit@3 | 10/12 / 11/12 | docs/rag_report.md |
| D | Semantic retrieval, 200-character chunks | hit@1 / hit@3 | 10/12 / 11/12 | docs/rag_report.md |
| D | Keyword baseline | hit@1 / hit@3 | 5/12 / 6/12 | docs/rag_report.md |
| D | answer() with MIN_SCORE 0.206 | correct / refused | 10/12 in-scope, 3/3 out-of-scope refused | docs/rag_report.md |
| E | Agent | Scenarios matching expected | 8/8 | docs/agent_report.md |

## Model card

**Intended use.** Support Swiggy care staff: flag orders at risk of a refund request so care can check them proactively, route tickets to one of six queues (MiniLM + MLP is used for routing), and answer policy questions with a cited policy ID. It is a decision-support tool, not an automatic refund or rejection system.

**Data.** Entirely **synthetic**: 4,000 orders (1,048 customers, 10.675% refunds), 900 tickets (150 per category) and a 12-policy handbook, all produced by `src/generate_data.py` with a fixed seed. No real customer data is used.

**Metrics.** Refund-risk champion (Tuned random forest): test ROC AUC 0.790; at RISK_THRESHOLD 0.2 it catches 46% of refunds with 38% precision. Ticket routing macro-F1: 0.978. Policy retrieval hit@1: 10/12. See the Results summary.

**Fairness (Part B).** On the test set at RISK_THRESHOLD, Metro orders are flagged 10.9% of the time and Tier-2 orders 19.9%; recall is 0.448 vs 0.500 and precision 0.435 vs 0.273. Tier-2 has only 166 test orders and 18 refunds, so these gaps are indicative. Mitigation to try: a separate threshold per city tier, then re-check.

**Known limitations.** Synthetic data, so real-world performance is unknown. Refund-risk recall is modest: most refunds are still missed at any useful threshold. RISK_THRESHOLD and the routing choice were made on the test set, so those test scores are optimistic. The mock LLM only repeats the first context chunk; it cannot combine policies or reason. Customer segments and Part A cleaning statistics were computed on all rows (a stated simplification).

**Human oversight rule.** The model never rejects a refund on its own. Every order flagged as high risk, and every refund request the system would deny, must be reviewed by a care executive before any action (policy P12). Compensation above INR 100 or any answer the agent refuses also goes to a person.

## Monitoring and retraining

| Signal | How it is measured | Trigger to retrain or review |
|---|---|---|
| Refund rate | Weekly share of orders with refund_requested = 1 | Moves more than 3 percentage points from the training rate of 10.7% for two weeks in a row |
| Delivery delay distribution | Weekly median and 90th percentile of delay_min; population stability index (PSI) against the training data | PSI above 0.2, or median delay shifts by more than 10 minutes |
| Ticket category mix | Weekly share of each predicted category vs the balanced training mix | Any category's share changes by more than 10 percentage points, or a new complaint type appears in reviewed tickets |
| Live model quality | Weekly ROC AUC and recall of the risk model on orders whose refund outcome is now known; routing accuracy on a sample of agent-reviewed tickets | ROC AUC below 0.70, or routing accuracy below 85% |
| Policy handbook | Changes to data/raw/policies.md | Any change: rebuild the policy store (no retraining needed) |

## Versioning

- **Git:** all code (`src/`, `app.py`), prompts, reports in `docs/`, `requirements.txt`, the README, small config files (`models/rag_config.json`, `models/ticket_router.json`) and the model registry.
- **DVC (data and model version control):** the data in `data/raw/` and `data/processed/` and the binary models in `models/` (`.pkl`, `.pt`) and the embeddings. They are large or binary, change with every rerun, and Git cannot diff them. DVC stores them outside Git and records a small hash file in Git, so each commit points to the exact data and model versions it used. (In this project they are committed to Git directly, as the brief requires everything to be in the repository; at production scale they would move to DVC.)
- **Why code alone is not enough:** a model is the product of code *and* a specific data version. If the orders file changes (new rows, a fixed bug, a different generator run), the same training code produces different parameters, a different threshold and different metrics. Reproducing `model_v2.pkl` therefore needs the exact data version it was trained on, plus the pinned library versions and random_state=42.

## Known issues and platform notes

- **macOS and XGBoost:** XGBoost needs the OpenMP runtime. Install it with `brew install libomp`. If Homebrew cannot install it, point XGBoost at the copy bundled with PyTorch for the current terminal session: `export DYLD_FALLBACK_LIBRARY_PATH="$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"`. Only training needs XGBoost; `src/train.py` imports it inside the function that builds the model, so prediction, the agent and the API do not.
- **macOS 14 and the Apple GPU (MPS):** the sentence-embedding model crashes on MPS with this PyTorch version, so `src/text.py` loads all-MiniLM-L6-v2 on the CPU (`device="cpu"`). For a model this small the difference in speed is negligible.
- **First run downloads a model:** all-MiniLM-L6-v2 (about 90 MB) is downloaded once and cached; later runs work offline.

## Responsible AI checklist

| Item | Status | Evidence |
|---|---|---|
| Data representativeness | not met | The data is synthetic; it covers 10 cities, both tiers and all categories (docs/eda_findings.md), but it cannot represent real customers. Real data would need to be checked before use. |
| Missing data and outliers handled | met | Median fills and IQR flag, not deletion (docs/data_audit.md) |
| Bias evaluated on all groups | met | Metro vs Tier-2 parity, recall and precision gaps (docs/modelling_report.md, section 8) |
| Stability under cross-validation | met | 5-fold stratified CV mean ± std and train-CV gaps (docs/modelling_report.md, sections 4 and 5) |
| Explainability | met | L1/L2 coefficients, impurity and permutation importance (docs/modelling_report.md, section 7); every agent answer cites its policy ID and has a Thought/Action/Observation trace (docs/agent_report.md) |
| Privacy | met | Synthetic data only, no real personal data; customers are pseudonymous IDs; the API runs on localhost and makes no external calls (mock LLM) |
| Human oversight for high-risk decisions | met | Human oversight rule in the Model card above; policy P12 requires human review before any automatic rejection |
| Continuous monitoring | met | Monitoring and retraining section above (five signals with triggers) |
