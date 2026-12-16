# Swiggy Care Copilot

## Overview
A single Python repository that predicts refund risk for food-delivery orders, routes care tickets to the right queue, answers care-policy questions from the policy handbook, and combines all three in a tool-using agent with memory, served through a local FastAPI app. All data is synthetic, produced by `src/generate_data.py`; it is not Swiggy's real data.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
brew install libomp            # macOS only, needed by XGBoost
pip install -r requirements.txt
```

## How to reproduce
Run from the repository root, in this order:
```bash
python src/generate_data.py        # data/raw/orders.csv, tickets.csv, policies.md
python -m src.data                 # data/processed/orders_clean.csv
python -m src.features             # data/processed/orders_features.csv
python -m src.report_part_a        # docs/data_audit.md, docs/eda_findings.md
python -m src.segments             # customer segments, orders_model.csv, models/segmenter.pkl
python -m src.train                # models/model_v1.pkl, model_v2.pkl, part_b_results.json (about 3 minutes)
python -m src.report_part_b        # docs/modelling_report.md, models/model_registry.md
python -m src.train_text           # ticket classifiers, embeddings, models/ticket_router.json (downloads all-MiniLM-L6-v2 once)
python -m src.report_part_c        # docs/text_report.md
python -m src.report_part_d        # policy store, MIN_SCORE (models/rag_config.json), docs/rag_report.md
python -m src.report_part_e        # 12-turn session, invalid inputs, 8 scenarios, docs/agent_report.md
```

## Repository layout
```
data/raw/          generator output, never edited
data/processed/    cleaned and derived files
notebooks/         optional exploration (not graded)
src/               all reusable code (generate_data, data, features, ...)
models/            serialized models and model_registry.md
prompts/           system prompt for the mock LLM
docs/              Markdown reports for Parts A to F
```

## Versions used
Python 3.14 (macOS, Apple Silicon), NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, XGBoost 3.4.1 (pinned in requirements.txt; the exact versions of each run are printed at the top of docs/data_audit.md). Generator output matches the brief's reference counts: 4,080 raw rows, 80 duplicates, 4,000 unique orders, 1,048 customers, 427 refunds (10.675%).
