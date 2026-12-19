"""Part F: start the API locally, log real requests, time batch vs real-time prediction,
and write docs/api_log.md and README.md.

Run: python -m src.report_part_f
"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from src.data import CLEAN_ORDERS
from src.predict import RISK_THRESHOLD, predict_batch, predict_one

HOST, PORT = "127.0.0.1", 8000
START_CMD = f"uvicorn app:app --host {HOST} --port {PORT}"
BASE = f"http://{HOST}:{PORT}"
BATCH_OUT = "data/processed/risk_scores.csv"


KNOWN_ISSUES = r"""## Known issues and platform notes

- **macOS and XGBoost:** XGBoost needs the OpenMP runtime. Install it with `brew install libomp`. If Homebrew cannot install it, point XGBoost at the copy bundled with PyTorch for the current terminal session: `export DYLD_FALLBACK_LIBRARY_PATH="$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"`. Only training needs XGBoost; `src/train.py` imports it inside the function that builds the model, so prediction, the agent and the API do not.
- **macOS 14 and the Apple GPU (MPS):** the sentence-embedding model crashes on MPS with this PyTorch version, so `src/text.py` loads all-MiniLM-L6-v2 on the CPU (`device="cpu"`). For a model this small the difference in speed is negligible.
- **First run downloads a model:** all-MiniLM-L6-v2 (about 90 MB) is downloaded once and cached; later runs work offline."""


def call(method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            status, payload = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, payload = e.code, json.loads(e.read())
    return status, payload, (time.perf_counter() - t0) * 1000


def order_payload(order_id):
    row = pd.read_csv(CLEAN_ORDERS).set_index("order_id", drop=False).loc[order_id].to_dict()
    row.pop("refund_requested")
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}


def start_server():
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", HOST, "--port", str(PORT)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            if call("GET", "/health")[0] == 200:
                return proc
        except Exception:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError("server did not start")


def api_requests():
    bad_order = order_payload("ORD000047")
    bad_order["order_value_inr"] = -250
    del bad_order["customer_id"]
    plan = [
        ("POST", "/predict-risk", order_payload("ORD000266")),
        ("POST", "/predict-risk", order_payload("ORD000047")),
        ("POST", "/predict-risk", bad_order),
        ("POST", "/triage", {"text": "My biryani came 50 minutes late and the rider was not answering"}),
        ("POST", "/triage", {"text": "Money got debited twice from my card but the order is not confirmed"}),
        ("POST", "/triage", {"text": "   "}),
        ("POST", "/ask", {"session_id": "demo-1", "message": "Hi, I am Meera. My order ORD000009 was late, what do I get?"}),
        ("POST", "/ask", {"session_id": "demo-1", "message": "How long does a UPI refund take?"}),
        ("POST", "/ask", {"message": "Where is my order?"}),
    ]
    log = [("GET", "/health", None, *call("GET", "/health"))]
    call("POST", "/triage", {"text": "warm-up"})        # first call loads the embedding model; not logged
    for method, path, body in plan:
        log.append((method, path, body, *call(method, path, body)))
    return log


def timing():
    df = pd.read_csv(CLEAN_ORDERS)
    records = df.drop(columns=["refund_requested"]).to_dict("records")
    predict_one(records[0])                                # warm-up (loads model and segments)
    t0 = time.perf_counter()
    singles = [predict_one(r) for r in records[:100]]
    one_total = time.perf_counter() - t0
    t0 = time.perf_counter()
    batch = predict_batch(CLEAN_ORDERS, BATCH_OUT)
    batch_total = time.perf_counter() - t0
    diff20 = float(np.max(np.abs(np.array(singles[:20]) - batch[:20])))
    csv20 = float(np.max(np.abs(pd.read_csv(BATCH_OUT)["risk_probability"].values[:20] - np.array(singles[:20]))))
    assert diff20 <= 1e-9 and csv20 <= 1e-6
    return {"one_avg_ms": one_total / 100 * 1000, "one_total_s": one_total, "batch_total_s": batch_total,
            "batch_per_order_ms": batch_total / len(df) * 1000, "n": len(df), "diff20": diff20, "csv20": csv20,
            "flagged": int((batch >= RISK_THRESHOLD).sum())}


def write_api_log(log, T):
    L = ["# API log (Part F)", "",
         "Server started locally with:", "", "```bash", START_CMD, "```", "",
         "Requests were sent by `python -m src.report_part_f` to the running server; each response is pasted as "
         "returned, with the response time measured around the HTTP call. The first `/triage` call (which loads "
         "the embedding model) was a warm-up and is not logged.", ""]
    for method, path, body, status, payload, ms in log:
        p = dict(payload)
        if path == "/ask" and "trace" in p:
            p["trace"] = p["trace"]
        L += [f"## {method} {path} → HTTP {status} ({ms:.1f} ms)", ""]
        if body is not None:
            L += ["Request:", "", "```json", json.dumps(body, indent=2), "```", ""]
        L += ["Response:", "", "```json", json.dumps(p, indent=2), "```", ""]
    L += ["## Batch versus real-time prediction (`src/predict.py`)", "",
          "| Mode | Orders | Total time | Time per order |", "|---|---|---|---|",
          f"| Real-time: `predict_one` × 100 | 100 | {T['one_total_s']:.3f} s (average {T['one_avg_ms']:.2f} ms per call) "
          f"| {T['one_avg_ms']:.2f} ms |",
          f"| Batch: one `predict_batch` call | {T['n']:,} | {T['batch_total_s']:.3f} s | {T['batch_per_order_ms']:.3f} ms |", "",
          f"Agreement on the first 20 orders: largest difference between `predict_batch` (in memory) and `predict_one` "
          f"= {T['diff20']:.1e} (required ≤ 1e-9); after writing and re-reading `{BATCH_OUT}` = {T['csv20']:.1e} "
          f"(required ≤ 1e-6). The batch run flags {T['flagged']:,} of {T['n']:,} orders at RISK_THRESHOLD "
          f"{RISK_THRESHOLD}.", "",
          "**Which mode for which care use case.** Batch suits the nightly list of yesterday's and today's orders to "
          "check proactively: thousands of orders are scored in one pass at a fraction of the per-order cost, and "
          "nobody is waiting for the answer. Real-time suits the live chat and the `/ask` and `/predict-risk` "
          "endpoints: a customer is waiting, only one order matters, and the answer must reflect that order right "
          "now. Batch is cheaper per order because the model, features and segment lookup are prepared once for the "
          "whole file instead of once per call.", ""]
    open("docs/api_log.md", "w").write("\n".join(L))


def write_readme(T):
    B = json.load(open("models/part_b_results.json"))
    C = json.load(open("models/part_c_results.json"))
    D = json.load(open("models/part_d_results.json"))
    E = json.load(open("models/part_e_results.json"))
    e_ok = sum(s["ok"] for s in E["scenarios"])
    champ = B["tuning"][B["champion"]]
    thr = next(t for t in B["thresholds"] if t["threshold"] == B["risk_threshold"])
    fm, ft = B["fairness"]["Metro"], B["fairness"]["Tier-2"]
    hit = lambda k: f"{sum(r[k] for r in D['eval'])}/12"
    router = "MiniLM + MLP" if C["chosen"] == "mlp" else "TF-IDF + logistic regression"
    L = ["# Swiggy Care Copilot", "",
         "## Overview",
         "A single Python repository that predicts refund risk for food-delivery orders, routes care tickets to the "
         "right queue, answers care-policy questions from the policy handbook, and combines all three in a tool-using "
         "agent with memory, served through a local FastAPI app. All data is synthetic, produced by "
         "`src/generate_data.py`; it is not Swiggy's real data.", "",
         "## Setup", "```bash", "python3 -m venv .venv", "source .venv/bin/activate",
         "brew install libomp            # macOS: needed by XGBoost (training only)",
         "pip install -r requirements.txt", "```",
         "The sentence-embedding model all-MiniLM-L6-v2 is downloaded once on first use and runs on the CPU.", "",
         "## How to reproduce", "Run from the repository root, in this order:", "```bash",
         "python src/generate_data.py        # data/raw/orders.csv, tickets.csv, policies.md",
         "python -m src.data                 # data/processed/orders_clean.csv",
         "python -m src.features             # data/processed/orders_features.csv",
         "python -m src.report_part_a        # docs/data_audit.md, docs/eda_findings.md",
         "python -m src.segments             # customer segments, orders_model.csv, models/segmenter.pkl",
         "python -m src.train                # models/model_v1.pkl, model_v2.pkl (about 3 minutes)",
         "python -m src.report_part_b        # docs/modelling_report.md, models/model_registry.md",
         "python -m src.train_text           # ticket classifiers, embeddings, models/ticket_router.json",
         "python -m src.report_part_c        # docs/text_report.md",
         "python -m src.report_part_d        # policy store, MIN_SCORE (models/rag_config.json), docs/rag_report.md",
         "python -m src.report_part_e        # 12-turn session, refusals, 8 scenarios, docs/agent_report.md",
         "python -m src.report_part_f        # starts the API, logs requests and timings, docs/api_log.md, README",
         "```", "Serve the API yourself with:", "```bash", START_CMD, "```",
         "Endpoints: `GET /health`, `POST /predict-risk`, `POST /triage`, `POST /ask` (interactive docs at "
         f"`{BASE}/docs`).", "",
         "## Repository layout", "```",
         "app.py             FastAPI app (Part F)",
         "data/raw/          generator output, never edited",
         "data/processed/    cleaned and derived files (features, segments, embeddings, policy store, batch scores)",
         "notebooks/         optional exploration (not graded)",
         "src/               all reusable code: data, features, segments, train, predict, text, rag, llm, tools,",
         "                   memory, agent, and one report_part_*.py per Part",
         "models/            serialized models, model_registry.md, results JSON, rag_config.json",
         "prompts/           system_prompt.md for the mock LLM",
         "docs/              Markdown reports for Parts A to F", "```", "",
         "## Versions used",
         "Python 3.14 (macOS 14, Apple Silicon); exact package versions are pinned in requirements.txt (NumPy 2.5.3, "
         "pandas 3.0.5, scikit-learn 1.9.1, XGBoost 3.4.1, PyTorch 2.15.0, sentence-transformers 6.3.0, FastAPI "
         "0.168.1). Generator output matches the brief's reference counts: 4,080 raw rows, 80 duplicates, 4,000 unique "
         "orders, 1,048 customers, 427 refunds (10.675%).", "",
         "## Results summary", "",
         "| Part | Model / method | Metric | Value | Source |", "|---|---|---|---|---|",
         f"| B | Refund risk champion: {B['champion']} | Test ROC AUC | {champ['roc_auc']:.3f} | docs/modelling_report.md |",
         f"| B | same, at RISK_THRESHOLD {B['risk_threshold']} | Precision / recall / F1 | {thr['precision']:.3f} / "
         f"{thr['recall']:.3f} / {thr['f1']:.3f} | docs/modelling_report.md |",
         f"| B | same | CV average precision | {champ['cv_score']:.4f} | docs/modelling_report.md |",
         f"| B | same | Test cost at threshold | INR {thr['cost_inr']:,} | docs/modelling_report.md |",
         f"| C | TF-IDF + logistic regression | Test macro-F1 | {C['clf1']['macro_f1']:.4f} | docs/text_report.md |",
         f"| C | MiniLM + PyTorch MLP | Test macro-F1 | {C['clf2']['macro_f1']:.4f} | docs/text_report.md |",
         f"| D | Semantic retrieval, section chunks | hit@1 / hit@3 | {hit('sec_hit1')} / {hit('sec_hit3')} | docs/rag_report.md |",
         f"| D | Semantic retrieval, 200-character chunks | hit@1 / hit@3 | {hit('fix_hit1')} / {hit('fix_hit3')} | docs/rag_report.md |",
         f"| D | Keyword baseline | hit@1 / hit@3 | {hit('kw_hit1')} / {hit('kw_hit3')} | docs/rag_report.md |",
         f"| D | answer() with MIN_SCORE {D['min_score']} | correct / refused | {sum(c['ok'] for c in D['checks'][:12])}/12 "
         f"in-scope, {sum(c['ok'] for c in D['checks'][12:])}/3 out-of-scope refused | docs/rag_report.md |",
         f"| E | Agent | Scenarios matching expected | {e_ok}/8 | docs/agent_report.md |", "",
         "## Model card", "",
         "**Intended use.** Support Swiggy care staff: flag orders at risk of a refund request so care can check them "
         f"proactively, route tickets to one of six queues ({router} is used for routing), and answer policy questions "
         "with a cited policy ID. It is a decision-support tool, not an automatic refund or rejection system.", "",
         "**Data.** Entirely **synthetic**: 4,000 orders (1,048 customers, 10.675% refunds), 900 tickets (150 per "
         "category) and a 12-policy handbook, all produced by `src/generate_data.py` with a fixed seed. No real "
         "customer data is used.", "",
         f"**Metrics.** Refund-risk champion ({B['champion']}): test ROC AUC {champ['roc_auc']:.3f}; at RISK_THRESHOLD "
         f"{B['risk_threshold']} it catches {thr['recall'] * 100:.0f}% of refunds with {thr['precision'] * 100:.0f}% "
         f"precision. Ticket routing macro-F1: {max(C['clf1']['macro_f1'], C['clf2']['macro_f1']):.3f}. Policy retrieval "
         f"hit@1: {hit('sec_hit1')}. See the Results summary.", "",
         f"**Fairness (Part B).** On the test set at RISK_THRESHOLD, Metro orders are flagged "
         f"{fm['predicted_risky_share'] * 100:.1f}% of the time and Tier-2 orders {ft['predicted_risky_share'] * 100:.1f}%; "
         f"recall is {fm['recall']:.3f} vs {ft['recall']:.3f} and precision {fm['precision']:.3f} vs {ft['precision']:.3f}. "
         f"Tier-2 has only {ft['n']} test orders and {ft['positives']} refunds, so these gaps are indicative. "
         "Mitigation to try: a separate threshold per city tier, then re-check.", "",
         "**Known limitations.** Synthetic data, so real-world performance is unknown. Refund-risk recall is modest: "
         "most refunds are still missed at any useful threshold. RISK_THRESHOLD and the routing choice were made on "
         "the test set, so those test scores are optimistic. The mock LLM only repeats the first context chunk; it "
         "cannot combine policies or reason. Customer segments and Part A cleaning statistics were computed on all "
         "rows (a stated simplification).", "",
         "**Human oversight rule.** The model never rejects a refund on its own. Every order flagged as high risk, "
         "and every refund request the system would deny, must be reviewed by a care executive before any action "
         "(policy P12). Compensation above INR 100 or any answer the agent refuses also goes to a person.", "",
         "## Monitoring and retraining", "",
         "| Signal | How it is measured | Trigger to retrain or review |", "|---|---|---|",
         "| Refund rate | Weekly share of orders with refund_requested = 1 | Moves more than 3 percentage points from "
         "the training rate of 10.7% for two weeks in a row |",
         "| Delivery delay distribution | Weekly median and 90th percentile of delay_min; population stability index "
         "(PSI) against the training data | PSI above 0.2, or median delay shifts by more than 10 minutes |",
         "| Ticket category mix | Weekly share of each predicted category vs the balanced training mix | Any category's "
         "share changes by more than 10 percentage points, or a new complaint type appears in reviewed tickets |",
         "| Live model quality | Weekly ROC AUC and recall of the risk model on orders whose refund outcome is now known; "
         "routing accuracy on a sample of agent-reviewed tickets | ROC AUC below 0.70, or routing accuracy below 85% |",
         "| Policy handbook | Changes to data/raw/policies.md | Any change: rebuild the policy store (no retraining "
         "needed) |", "",
         "## Versioning", "",
         "- **Git:** all code (`src/`, `app.py`), prompts, reports in `docs/`, `requirements.txt`, the README, small "
         "config files (`models/rag_config.json`, `models/ticket_router.json`) and the model registry.",
         "- **DVC (data and model version control):** the data in `data/raw/` and `data/processed/` and the binary "
         "models in `models/` (`.pkl`, `.pt`) and the embeddings. They are large or binary, change with every rerun, "
         "and Git cannot diff them. DVC stores them outside Git and records a small hash file in Git, so each commit "
         "points to the exact data and model versions it used. (In this project they are committed to Git directly, "
         "as the brief requires everything to be in the repository; at production scale they would move to DVC.)",
         "- **Why code alone is not enough:** a model is the product of code *and* a specific data version. If the "
         "orders file changes (new rows, a fixed bug, a different generator run), the same training code produces "
         "different parameters, a different threshold and different metrics. Reproducing `model_v2.pkl` therefore "
         "needs the exact data version it was trained on, plus the pinned library versions and random_state=42.", "",
         *KNOWN_ISSUES.splitlines(), "",
         "## Responsible AI checklist", "",
         "| Item | Status | Evidence |", "|---|---|---|",
         "| Data representativeness | not met | The data is synthetic; it covers 10 cities, both tiers and all categories "
         "(docs/eda_findings.md), but it cannot represent real customers. Real data would need to be checked before use. |",
         "| Missing data and outliers handled | met | Median fills and IQR flag, not deletion (docs/data_audit.md) |",
         "| Bias evaluated on all groups | met | Metro vs Tier-2 parity, recall and precision gaps "
         "(docs/modelling_report.md, section 8) |",
         "| Stability under cross-validation | met | 5-fold stratified CV mean ± std and train-CV gaps "
         "(docs/modelling_report.md, sections 4 and 5) |",
         "| Explainability | met | L1/L2 coefficients, impurity and permutation importance (docs/modelling_report.md, "
         "section 7); every agent answer cites its policy ID and has a Thought/Action/Observation trace "
         "(docs/agent_report.md) |",
         "| Privacy | met | Synthetic data only, no real personal data; customers are pseudonymous IDs; the API runs on "
         "localhost and makes no external calls (mock LLM) |",
         "| Human oversight for high-risk decisions | met | Human oversight rule in the Model card above; policy P12 "
         "requires human review before any automatic rejection |",
         "| Continuous monitoring | met | Monitoring and retraining section above (five signals with triggers) |", ""]
    open("README.md", "w").write("\n".join(L))


def main():
    T = timing()
    proc = start_server()
    try:
        log = api_requests()
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    write_api_log(log, T)
    write_readme(T)
    statuses = [(p, s) for _, p, _, s, _, _ in log]
    print(f"API calls: {statuses}")
    print(f"predict_one avg {T['one_avg_ms']:.2f} ms | predict_batch {T['batch_total_s']:.2f} s for {T['n']} | "
          f"max diff (20 orders) {T['diff20']:.1e}")


if __name__ == "__main__":
    main()
