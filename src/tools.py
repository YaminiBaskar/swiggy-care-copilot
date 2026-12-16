"""Part E: the agent's four tools. Each returns a dictionary; bad input returns {"error": ...} instead of raising."""
import re

import pandas as pd

from src.data import CLEAN_ORDERS

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
_orders = {}


def _order_row(order_id):
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id):
        return None, {"error": f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"}
    if "df" not in _orders:
        _orders["df"] = pd.read_csv(CLEAN_ORDERS).set_index("order_id", drop=False)
    df = _orders["df"]
    if order_id not in df.index:
        return None, {"error": f"order {order_id} not found"}
    return df.loc[order_id], None


def get_order_details(order_id):
    """Look the order up in data/processed/orders_clean.csv.
    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min,
    order_value_inr and membership_level; or {"error": ...} for a malformed or unknown ID."""
    row, err = _order_row(order_id)
    if err:
        return err
    return {"order_id": order_id, "city": row["city"], "payment_mode": row["payment_mode"],
            "promised_eta_min": int(row["promised_eta_min"]), "actual_delivery_min": int(row["actual_delivery_min"]),
            "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
            "order_value_inr": int(row["order_value_inr"]), "membership_level": row["membership_level"]}


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: delay >= 60 min -> INR 100, delay >= 30 min -> INR 50, otherwise INR 0.
    Returns order_id, delay_min, compensation_inr and policy_id; or {"error": ...}."""
    d = get_order_details(order_id)
    if "error" in d:
        return d
    delay = d["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "promised_eta_min": d["promised_eta_min"],
            "actual_delivery_min": d["actual_delivery_min"], "delay_min": delay,
            "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Build the order's features with the Part A functions, score it with models/model_v2.pkl,
    and return the risk probability and whether it is at or above RISK_THRESHOLD; or {"error": ...}."""
    from src.predict import RISK_THRESHOLD, predict_one
    row, err = _order_row(order_id)
    if err:
        return err
    p = predict_one(row.to_dict(), version="v2")
    return {"order_id": order_id, "risk_probability": round(p, 4), "risk_threshold": RISK_THRESHOLD,
            "high_risk": p >= RISK_THRESHOLD, "model_version": "v2"}


def search_policy(query):
    """Run the Part D retrieval and return the top-3 policy chunks (policy_id, score, text)."""
    from src.rag import retrieve
    if not str(query).strip():
        return {"error": "empty query"}
    hits = retrieve(query, k=3)
    return {"query": query, "results": [{"policy_id": h["id"], "score": round(h["score"], 4), "text": h["body"]}
                                        for h in hits]}
