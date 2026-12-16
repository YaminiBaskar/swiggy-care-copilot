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
Python 3.13, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1. Generator output matches the brief's reference counts: 4,080 raw rows, 80 duplicates, 4,000 unique orders, 1,048 customers, 427 refunds (10.675%).
