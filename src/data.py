"""Part A: reading, auditing and cleaning the raw orders and tickets."""
import pandas as pd

RAW_ORDERS = "data/raw/orders.csv"
RAW_TICKETS = "data/raw/tickets.csv"
CLEAN_ORDERS = "data/processed/orders_clean.csv"


def read_orders(path=RAW_ORDERS):
    """Read the orders CSV into a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path=RAW_TICKETS):
    """Read the tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return shape, dtypes, missing counts, duplicate count and describe() of the numeric columns."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(s):
    """Return (lower, upper) fences of the 1.5 x IQR rule for a numeric Series."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clean_orders(df):
    """Clean the raw orders.

    - drop exact duplicate rows (keep the first occurrence)
    - parse order_date with the explicit format DD-MM-YYYY
    - fill missing restaurant_rating and customer_age with their medians
    - flag order_value_inr outliers (1.5 x IQR rule) in is_high_value_order instead of deleting them
    """
    out = df.drop_duplicates(keep="first").copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y")
    out["restaurant_rating"] = out["restaurant_rating"].fillna(out["restaurant_rating"].median())
    out["customer_age"] = out["customer_age"].fillna(out["customer_age"].median())
    low, high = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < low) | (out["order_value_inr"] > high)
    out = out.reset_index(drop=True)
    assert len(out) == out["order_id"].nunique()
    assert out.isna().sum().sum() == 0
    return out


if __name__ == "__main__":
    clean = clean_orders(read_orders())
    clean.to_csv(CLEAN_ORDERS, index=False)
    print("orders_clean", clean.shape, "high value flagged:", int(clean.is_high_value_order.sum()))
