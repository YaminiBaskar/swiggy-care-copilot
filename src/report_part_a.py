"""Part A: writes docs/data_audit.md and docs/eda_findings.md from the committed data.
Run:  python -m src.report_part_a"""
import platform
import numpy as np
import pandas as pd
from src.data import read_orders, audit_orders, clean_orders, iqr_fences
from src.features import build_features, DISTANCE_EDGES, DISTANCE_LABELS, MEMBERSHIP_ORDER


def md(df, index=True):
    return df.to_markdown(index=index)


raw = read_orders()
a = audit_orders(raw)
clean = clean_orders(raw)
feat = build_features(clean)
dedup = raw.drop_duplicates()
low, high = iqr_fences(dedup["order_value_inr"])

audit = f"""# Data audit (Part A)

Versions: Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}.

## Raw orders
- Shape: **{a['shape'][0]} rows x {a['shape'][1]} columns**
- Fully duplicated rows: **{a['duplicates']}**
- Unique orders after removing duplicates: **{dedup['order_id'].nunique()}**, distinct customers: **{dedup['customer_id'].nunique()}**
- Refund rate (unique orders): **{dedup['refund_requested'].mean()*100:.3f}%** ({int(dedup['refund_requested'].sum())} of {len(dedup)})

### Column types and missing values
{md(pd.DataFrame({'dtype': a['dtypes'], 'missing (raw)': a['missing'], 'missing (after dedup)': dedup.isna().sum()}))}

### Numeric summary (raw)
{md(a['describe'].round(2))}

## Cleaning choices (`clean_orders`)
1. **Duplicates.** The 80 exact duplicate rows are dropped, keeping the first occurrence, which leaves {len(clean)} rows with a unique `order_id`.
2. **Dates.** `order_date` is text in DD-MM-YYYY form; it is parsed with the explicit format `%d-%m-%Y` so days and months can never be swapped.
3. **restaurant_rating** ({int(dedup['restaurant_rating'].isna().sum())} missing after dedup) is filled with the **median ({dedup['restaurant_rating'].median():.1f})**. Ratings are bounded (2.5 to 5.0) and slightly skewed, so the median is a typical value that is not pulled by extremes, and it keeps the filled value on the real rating scale.
4. **customer_age** ({int(dedup['customer_age'].isna().sum())} missing after dedup) is filled with the **median ({dedup['customer_age'].median():.0f})**. Ages are roughly uniform between 18 and 65; the median is robust and, unlike the mean, is an age that occurs in the data.
5. **Outliers in order_value_inr are flagged, not deleted.** The 1.5 x IQR fences are {low:.1f} and {high:.1f} INR; **{int(clean['is_high_value_order'].sum())} orders** fall outside and get `is_high_value_order = True`. Deleting them would be wrong here: most are genuine high-value orders from premium customers (the rule flags about 10% of orders, far more than the 8 injected extremes), they are real business events that can still need a refund, and removing them would bias the model towards cheap orders.

Result: **{clean.shape[0]} rows x {clean.shape[1]} columns, {int(clean.isna().sum().sum())} missing values, {clean['order_id'].nunique()} unique order IDs**, saved to `data/processed/orders_clean.csv`.

## Feature choices (`build_features`)
- **distance_band** edges (km, left-closed): {DISTANCE_EDGES} with labels {DISTANCE_LABELS}. The data range is {clean['delivery_distance_km'].min()} to {clean['delivery_distance_km'].max()} km, so every row lands in a band ({int((feat['distance_band']=='nan').sum())} missing).
{md(feat['distance_band'].value_counts().sort_index().rename('orders').to_frame())}
- **membership_level_code** uses the explicit mapping {MEMBERSHIP_ORDER}. An alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, which tells the model that Silver is "higher" than Gold. That breaks the real order Basic < Silver < Gold that comes from the number of orders in the last 90 days.
- **One-hot columns** for `city_tier`, `cuisine_category`, `payment_mode` and `weather`, built from fixed category lists so a single new order gets exactly the same columns.
- **No scaling in `build_features`.** Scaling is fitted later inside modelling on the training split only, so the test set never influences the scaler's mean and standard deviation and test metrics stay honest. Known simplification: the cleaning statistics (medians, IQR fences) here and the customer segmentation in Part B are computed on all rows by design.

Feature table: **{feat.shape[0]} rows x {feat.shape[1]} columns**, saved to `data/processed/orders_features.csv`.
"""
open("docs/data_audit.md", "w").write(audit)

# ---------------- EDA
cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
d = dedup  # EDA on the 4,000 unique raw orders
five = pd.DataFrame({c: d[c].quantile([0, .25, .5, .75, 1]).values for c in cols},
                    index=["min", "Q1", "median", "Q3", "max"]).T
five["skew"] = [d[c].skew() for c in cols]
out = []
for c in cols:
    lo, hi = iqr_fences(d[c].dropna())
    out.append({"column": c, "lower fence": round(lo, 2), "upper fence": round(hi, 2),
                "outliers": int(((d[c] < lo) | (d[c] > hi)).sum())})
num = d.select_dtypes("number").drop(columns=["refund_requested"])
corr = num.corrwith(d["refund_requested"]).to_frame("corr")
corr = corr.reindex(corr["corr"].abs().sort_values(ascending=False).index).round(4)
rate = lambda g: (d.groupby(g)["refund_requested"].agg(["count", "mean"])
                  .assign(refund_rate_pct=lambda x: (x["mean"] * 100).round(2)).drop(columns="mean"))
most = five["skew"].abs().idxmax()
eda = f"""# EDA findings (Part A)

All numbers are computed on the {len(d)} unique raw orders (duplicates removed, missing values not filled).

## (a) Five-number summary
{md(five.round(2))}

**Most skewed: `{most}`** (skew {five.loc[most,'skew']:.2f}). Most orders sit in a narrow band, but a long right tail of premium orders and the injected 4,500 to 9,000 INR extremes pull the maximum far above Q3.

## (b) Outliers by the 1.5 x IQR rule
{md(pd.DataFrame(out), index=False)}

## (c) Correlation of numeric columns with refund_requested (sorted by absolute value)
{md(corr)}

Delivery time and restaurant rating carry the strongest linear signal; most customer attributes are close to zero.

## (d) Refund rate by group
### By city_tier
{md(rate('city_tier'))}
### By payment_mode
{md(rate('payment_mode'))}
### By weather
{md(rate('weather'))}
"""
open("docs/eda_findings.md", "w").write(eda)
print(five.round(2)); print(pd.DataFrame(out)); print(corr.head(5)); print(rate('city_tier')); print(rate('weather'))
