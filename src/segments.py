"""Part B: customer segments with K-Means."""
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
ORDERS_MODEL = "data/processed/orders_model.csv"
CUSTOMER_SEGMENTS = "data/processed/customer_segments.csv"
KSCAN = "data/processed/segment_kscan.csv"
PROFILE = "data/processed/segment_profile.csv"
SEGMENTER = "models/segmenter.pkl"
CHOSEN_K = 3  # chosen from the K scan: highest silhouette and the clear elbow in inertia


def customer_table(features):
    """One row per customer_id with the three segmentation columns."""
    return features.groupby("customer_id")[SEG_COLS].first().reset_index()


def scan_k(customers, k_values=range(2, 7)):
    """Standardise and run K-Means for each K; return inertia and silhouette per K."""
    X = StandardScaler().fit_transform(customers[SEG_COLS])
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"K": k, "inertia": round(km.inertia_, 1),
                     "silhouette": round(silhouette_score(X, km.labels_), 4)})
    return pd.DataFrame(rows)


def fit_segments(customers, k=CHOSEN_K):
    """Fit the scaler and K-Means; return (scaler, kmeans, labels)."""
    scaler = StandardScaler().fit(customers[SEG_COLS])
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaler.transform(customers[SEG_COLS]))
    return scaler, km, km.labels_


def name_segments(profile):
    """Give each segment a short business name from its profile."""
    names = {}
    by_orders = profile.sort_values("mean_orders_last_90d")
    by_tenure = profile.sort_values("mean_customer_tenure_days")
    for seg, row in profile.iterrows():
        if seg == by_orders.index[-1]:
            names[seg] = "Frequent regulars"
        elif seg == by_tenure.index[0]:
            names[seg] = "New occasional"
        else:
            names[seg] = "Loyal occasional"
    return names


def segment_profile(customers, orders):
    """Per segment: customers, means of the three columns, order-level refund rate."""
    p = customers.groupby("segment").agg(
        customers=("customer_id", "count"),
        mean_orders_last_90d=("orders_last_90d", "mean"),
        mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
        mean_customer_tenure_days=("customer_tenure_days", "mean"),
    )
    p["refund_rate_pct"] = orders.groupby("segment")["refund_requested"].mean() * 100
    p["segment_name"] = pd.Series(name_segments(p))
    return p.round(2)


if __name__ == "__main__":
    features = pd.read_csv(FEATURES)
    customers = customer_table(features)
    kscan = scan_k(customers)
    kscan.to_csv(KSCAN, index=False)
    print(kscan.to_string(index=False))

    scaler, km, labels = fit_segments(customers)
    customers["segment"] = labels
    customers[["customer_id", "segment"]].to_csv(CUSTOMER_SEGMENTS, index=False)
    joblib.dump({"scaler": scaler, "kmeans": km, "columns": SEG_COLS}, SEGMENTER)

    orders = features.merge(customers[["customer_id", "segment"]], on="customer_id", how="left")
    assert orders["segment"].notna().all() and len(orders) == 4000
    orders.to_csv(ORDERS_MODEL, index=False)

    profile = segment_profile(customers, orders)
    profile.to_csv(PROFILE)
    print(profile.to_string())
