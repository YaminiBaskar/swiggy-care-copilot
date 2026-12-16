# Data audit (Part A)

Versions: Python 3.14.3, NumPy 2.5.3, pandas 3.0.5.

## Raw orders
- Shape: **4080 rows x 21 columns**
- Fully duplicated rows: **80**
- Unique orders after removing duplicates: **4000**, distinct customers: **1048**
- Refund rate (unique orders): **10.675%** (427 of 4000)

### Column types and missing values
|                      | dtype   |   missing (raw) |   missing (after dedup) |
|:---------------------|:--------|----------------:|------------------------:|
| order_id             | str     |               0 |                       0 |
| customer_id          | str     |               0 |                       0 |
| order_date           | str     |               0 |                       0 |
| order_hour           | int64   |               0 |                       0 |
| city                 | str     |               0 |                       0 |
| city_tier            | str     |               0 |                       0 |
| cuisine_category     | str     |               0 |                       0 |
| membership_level     | str     |               0 |                       0 |
| payment_mode         | str     |               0 |                       0 |
| weather              | str     |               0 |                       0 |
| items_count          | int64   |               0 |                       0 |
| order_value_inr      | int64   |               0 |                       0 |
| delivery_distance_km | float64 |               0 |                       0 |
| promised_eta_min     | int64   |               0 |                       0 |
| actual_delivery_min  | int64   |               0 |                       0 |
| restaurant_rating    | float64 |             169 |                     165 |
| customer_age         | float64 |             195 |                     189 |
| customer_tenure_days | int64   |               0 |                       0 |
| orders_last_90d      | int64   |               0 |                       0 |
| avg_order_value_inr  | int64   |               0 |                       0 |
| refund_requested     | int64   |               0 |                       0 |

### Numeric summary (raw)
|       |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count |      4080    |       4080    |           4080    |                4080    |            4080    |               4080    |             3911    |        3885    |                4080    |           4080    |               4080    |            4080    |
| mean  |        17.28 |          3.59 |            397.34 |                   4.13 |              36.51 |                 50.96 |                4.08 |          40.8  |                 557.57 |             10.91 |                370.72 |               0.11 |
| std   |         3.78 |          1.58 |            370.4  |                   2.37 |               9.92 |                 18.84 |                0.49 |          13.89 |                 293.42 |              5.78 |                184.17 |               0.31 |
| min   |        10    |          1    |             95    |                   0.4  |              15    |                 13    |                2.5  |          18    |                   3    |              1    |                156    |               0    |
| 25%   |        14    |          2    |            244.75 |                   2.4  |              29    |                 39    |                3.7  |          28    |                 417.75 |              5    |                262    |               0    |
| 50%   |        18    |          3    |            312    |                   3.7  |              35    |                 49    |                4.1  |          41    |                 588    |             13    |                298.5  |               0    |
| 75%   |        20    |          5    |            430    |                   5.4  |              42    |                 59    |                4.4  |          53    |                 755    |             15    |                355    |               0    |
| max   |        23    |          9    |           8874    |                  14    |              80    |                290    |                5    |          65    |                1309    |             22    |                963    |               1    |

## Cleaning choices (`clean_orders`)
1. **Duplicates.** The 80 exact duplicate rows are dropped, keeping the first occurrence, which leaves 4000 rows with a unique `order_id`.
2. **Dates.** `order_date` is text in DD-MM-YYYY form; it is parsed with the explicit format `%d-%m-%Y` so days and months can never be swapped.
3. **restaurant_rating** (165 missing after dedup) is filled with the **median (4.1)**. Ratings are bounded (2.5 to 5.0) and slightly skewed, so the median is a typical value that is not pulled by extremes, and it keeps the filled value on the real rating scale.
4. **customer_age** (189 missing after dedup) is filled with the **median (41)**. Ages are roughly uniform between 18 and 65; the median is robust and, unlike the mean, is an age that occurs in the data.
5. **Outliers in order_value_inr are flagged, not deleted.** The 1.5 x IQR fences are -31.0 and 705.0 INR; **410 orders** fall outside and get `is_high_value_order = True`. Deleting them would be wrong here: most are genuine high-value orders from premium customers (the rule flags about 10% of orders, far more than the 8 injected extremes), they are real business events that can still need a refund, and removing them would bias the model towards cheap orders.

Result: **4000 rows x 22 columns, 0 missing values, 4000 unique order IDs**, saved to `data/processed/orders_clean.csv`.

## Feature choices (`build_features`)
- **distance_band** edges (km, left-closed): [0, 2, 4, 6, 9, 15] with labels ['0-2km', '2-4km', '4-6km', '6-9km', '9km+']. The data range is 0.4 to 14.0 km, so every row lands in a band (0 missing).
| distance_band   |   orders |
|:----------------|---------:|
| 0-2km           |      676 |
| 2-4km           |     1483 |
| 4-6km           |     1062 |
| 6-9km           |      612 |
| 9km+            |      167 |
- **membership_level_code** uses the explicit mapping {'Basic': 0, 'Silver': 1, 'Gold': 2}. An alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, which tells the model that Silver is "higher" than Gold. That breaks the real order Basic < Silver < Gold that comes from the number of orders in the last 90 days.
- **One-hot columns** for `city_tier`, `cuisine_category`, `payment_mode` and `weather`, built from fixed category lists so a single new order gets exactly the same columns.
- **No scaling in `build_features`.** Scaling is fitted later inside modelling on the training split only, so the test set never influences the scaler's mean and standard deviation and test metrics stay honest. Known simplification: the cleaning statistics (medians, IQR fences) here and the customer segmentation in Part B are computed on all rows by design.

Feature table: **4000 rows x 37 columns**, saved to `data/processed/orders_features.csv`.
