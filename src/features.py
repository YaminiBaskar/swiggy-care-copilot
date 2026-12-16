"""Part A: feature engineering on the cleaned orders."""
import pandas as pd

FEATURES = "data/processed/orders_features.csv"

DISTANCE_EDGES = [0, 2, 4, 6, 9, 15]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-6km", "6-9km", "9km+"]
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}
NOMINAL = ["city_tier", "cuisine_category", "payment_mode", "weather"]
# fixed category lists, so a single order gets the same one-hot columns as the full table
CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df):
    """Build the model features from cleaned orders (no scaling here; scaling happens in Part B)."""
    d = df.copy()
    d["order_date"] = pd.to_datetime(d["order_date"])
    out = pd.DataFrame({"order_id": d["order_id"], "customer_id": d["customer_id"]})
    out["order_month"] = d["order_date"].dt.month
    out["order_dayofweek"] = d["order_date"].dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)
    for c in ["order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
              "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
              "orders_last_90d", "avg_order_value_inr"]:
        out[c] = d[c]
    out["is_high_value_order"] = d["is_high_value_order"].astype(int)
    out["delay_min"] = d["actual_delivery_min"] - d["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / d["promised_eta_min"]
    out["value_per_item"] = d["order_value_inr"] / d["items_count"]
    out["distance_band"] = pd.cut(d["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, right=False).astype(str)
    out["membership_level_code"] = d["membership_level"].map(MEMBERSHIP_ORDER)
    for c in NOMINAL:
        for v in CATEGORIES[c]:
            out[f"{c}_{v}"] = (d[c] == v).astype(int)
    if "refund_requested" in d:
        out["refund_requested"] = d["refund_requested"]
    return out


if __name__ == "__main__":
    from src.data import CLEAN_ORDERS
    f = build_features(pd.read_csv(CLEAN_ORDERS))
    f.to_csv(FEATURES, index=False)
    print("orders_features", f.shape)
    print(f["distance_band"].value_counts().sort_index().to_dict())
