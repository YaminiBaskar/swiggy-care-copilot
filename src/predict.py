"""Parts B and F: load a versioned refund-risk model and score orders.

RISK_THRESHOLD is the cheapest threshold in the Part B cost table
(false positive INR 15, false negative INR 120); see docs/modelling_report.md.
"""
import joblib
import pandas as pd

from src.features import build_features
from src.segments import CUSTOMER_SEGMENTS, SEGMENTER
from src.train import make_X

RISK_THRESHOLD = 0.2
DEFAULT_VERSION = "v2"
MODEL_FILES = {"v1": "models/model_v1.pkl", "v2": "models/model_v2.pkl"}

_cache = {}


def load_model(version=DEFAULT_VERSION):
    """Load models/model_<version>.pkl; returns a dict with model, name and feature columns."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {list(MODEL_FILES)}")
    if version not in _cache:
        _cache[version] = joblib.load(MODEL_FILES[version])
    return _cache[version]


def _segments():
    if "segments" not in _cache:
        _cache["segments"] = pd.read_csv(CUSTOMER_SEGMENTS).set_index("customer_id")["segment"]
        _cache["segmenter"] = joblib.load(SEGMENTER)
    return _cache["segments"], _cache["segmenter"]


def _add_segment(feats):
    """Look up each customer's segment; a customer not in the mapping is assigned by the saved K-Means."""
    seg_map, segmenter = _segments()
    feats = feats.copy()
    feats["segment"] = feats["customer_id"].map(seg_map)
    unknown = feats["segment"].isna()
    if unknown.any():
        Z = segmenter["scaler"].transform(feats.loc[unknown, segmenter["columns"]])
        feats.loc[unknown, "segment"] = segmenter["kmeans"].predict(Z)
    feats["segment"] = feats["segment"].astype(int)
    return feats


def _score(clean_df, version):
    bundle = load_model(version)
    X = make_X(_add_segment(build_features(clean_df)))[bundle["columns"]]
    return bundle["model"].predict_proba(X)[:, 1]


def predict_one(order_dict, version=DEFAULT_VERSION):
    """Risk probability for one cleaned order (all cleaned columns except refund_requested)."""
    row = pd.DataFrame([{k: v for k, v in order_dict.items() if k != "refund_requested"}])
    return float(_score(row, version)[0])


def predict_batch(input_csv, output_csv, version=DEFAULT_VERSION):
    """Score every order in a cleaned-orders CSV, write order_id, probability and flag, return the probabilities."""
    df = pd.read_csv(input_csv)
    proba = _score(df.drop(columns=["refund_requested"], errors="ignore"), version)
    out = pd.DataFrame({"order_id": df["order_id"], "risk_probability": proba,
                        "risky": proba >= RISK_THRESHOLD})
    out.to_csv(output_csv, index=False)
    return proba
