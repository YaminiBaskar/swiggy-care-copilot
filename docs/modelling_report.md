# Modelling report (Part B)

All numbers below are written by `python -m src.report_part_b` from the saved outputs of `src/segments.py` and `src/train.py` (random_state=42 throughout).

## 1. Customer segments (K-Means)

Customer table: 1,048 rows (one per customer_id) with orders_last_90d, avg_order_value_inr and customer_tenure_days, standardised with StandardScaler before K-Means.

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 1473.6 | 0.5337 |
| 3 | 465.9 | 0.7000 |
| 4 | 362.4 | 0.5825 |
| 5 | 305.2 | 0.5777 |
| 6 | 260.4 | 0.4919 |

**Chosen K = 3.** K=3 has the highest silhouette (0.7000), so its clusters are the most clearly separated. Inertia also shows its sharpest elbow there: it falls from 1473.6 at K=2 to 465.9 at K=3, and only slowly after that, so extra clusters add little. Both measures point to K=3.

### Segment profile

| Segment | Business name | Customers | Mean orders_last_90d | Mean avg_order_value_inr | Mean customer_tenure_days | Order-level refund rate |
|---|---|---|---|---|---|---|
| 0 | New occasional | 366 | 2.22 | 325.95 | 60.99 | 11.41% |
| 1 | Frequent regulars | 412 | 14.00 | 278.58 | 704.57 | 9.90% |
| 2 | Loyal occasional | 270 | 5.12 | 740.00 | 510.99 | 12.78% |

Names: *Frequent regulars* order most often and have the longest tenure; *New occasional* are recent customers who order rarely; *Loyal occasional* have long tenure and the highest basket value but order less often.

Saved: `data/processed/orders_model.csv` (features + segment), `data/processed/customer_segments.csv` (customer_id, segment) and `models/segmenter.pkl` (scaler + K-Means). A new order gets its segment by looking up its customer_id; an unseen customer is assigned with the saved scaler and K-Means.

## 2. Train/test split

80/20 split of orders_model.csv, stratified on refund_requested, random_state=42. Segment is one-hot encoded for modelling (41 model features).

| Part | No refund (0) | Refund (1) | Refund rate |
|---|---|---|---|
| Train | 2858 | 342 | 10.688% |
| Test | 715 | 85 | 10.625% |

## 3. Baseline and the right metric

A model that always predicts "no refund" scores **89.4% accuracy** on the test set. Accuracy is a poor measure here because about 89% of orders are non-refunds, so a model that never finds a single refund still looks excellent. What matters is how many refunds we catch (recall) and how many flags are correct (precision), so we report precision, recall, F1 and ROC AUC instead.

### Logistic regression (StandardScaler fitted on the training part only), threshold 0.5

|  | Predicted: no refund | Predicted: refund |
|---|---|---|
| Actual: no refund | 713 | 2 |
| Actual: refund | 67 | 18 |

Precision 0.900, recall 0.212, F1 0.343, ROC AUC 0.793 (accuracy 91.4%).

## 4. Ensembles and cross-validation

Random forest uses 300 trees with oob_score=True; XGBoost uses its defaults. Test metrics use threshold 0.5. CV = 5-fold stratified cross-validation (shuffle, random_state=42) on the training part only.

| Model | Test precision | Test recall | Test F1 | Test ROC AUC | CV ROC AUC (mean ± std) | Train ROC AUC | Train − CV gap |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.900 | 0.212 | 0.343 | 0.793 | 0.766 ± 0.027 | 0.792 | 0.026 (no meaningful overfitting) |
| Random forest | 0.941 | 0.188 | 0.314 | 0.736 | 0.735 ± 0.021 | 1.000 | 0.265 (overfits) |
| XGBoost | 0.704 | 0.224 | 0.339 | 0.727 | 0.716 ± 0.016 | 1.000 | 0.284 (overfits) |

Logistic regression's training and CV scores are close, so it generalises as expected. The untuned random forest and XGBoost reach a perfect training ROC AUC of 1.000 but much lower CV scores, so they memorise the training orders; the gap column gives the size of that overfitting.

## 5. Tuning

Scoring metric for both searches: **average_precision** (area under the precision-recall curve). With only about 11% positives, ROC AUC can look good while precision on the refund class is poor; average precision summarises precision and recall for the refund class across all thresholds, which is what the care team acts on.

- GridSearchCV on the random forest over max_depth ['4', '8', 'None'], min_samples_leaf ['1', '5', '20'], max_features ['sqrt', '0.5', '1.0']: **27 combinations** × 5 folds.
- RandomizedSearchCV on XGBoost with n_iter=25 (random_state=42): **25 combinations** × 5 folds, sampled from n_estimators, max_depth, learning_rate, subsample, colsample_bytree and min_child_weight.

| Model | best_params_ | CV average precision | Test precision | Test recall | Test F1 | Test ROC AUC |
|---|---|---|---|---|---|---|
| Tuned random forest | {"max_depth": 4, "max_features": 0.5, "min_samples_leaf": 20} | 0.4079 | 1.000 | 0.176 | 0.300 | 0.790 |
| Tuned XGBoost | {"colsample_bytree": 0.8271, "learning_rate": 0.0163, "max_depth": 3, "min_child_weight": 2, "n_estimators": 301, "subsample": 0.9579} | 0.4024 | 0.947 | 0.212 | 0.346 | 0.779 |

**Champion: Tuned random forest**, chosen because it has the higher cross-validated average precision (0.4079 vs 0.4024). The choice uses the CV score only, not the test score. Tuning applies to the two ensembles, so the champion is chosen between the tuned models; the untuned logistic regression stays as the baseline version v1. (For reference, the untuned models' CV average precision: Logistic regression 0.4122, Random forest 0.3767, XGBoost 0.3434.)

## 6. Decision threshold with a cost

Champion probabilities on the test set. Cost = false positives × INR 15 + false negatives × INR 120.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total cost |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 652 | 63 | 46 | 39 | 0.382 | 0.459 | 0.417 | INR 6,465 |
| 0.3 | 703 | 12 | 61 | 24 | 0.667 | 0.282 | 0.397 | INR 7,500 |
| 0.4 | 713 | 2 | 67 | 18 | 0.900 | 0.212 | 0.343 | INR 8,070 |
| 0.5 | 715 | 0 | 70 | 15 | 1.000 | 0.176 | 0.300 | INR 8,400 |

The cheapest threshold is **0.2**, recorded as `RISK_THRESHOLD` in `src/predict.py`. A missed refund costs eight times a needless check, so a low threshold pays off. Limitation: this threshold was chosen on the test set, so its cost is an optimistic estimate; a fresh hold-out or CV predictions would give an unbiased one.

## 7. Regularization and interpretation

Logistic regression on the standardised training data, C=0.1 for both, solver **saga** (supports both penalties; the default lbfgs does not support L1).

| Penalty | Coefficients exactly zero | Total coefficients | Test ROC AUC |
|---|---|---|---|
| L2 | 0 | 41 | 0.792 |
| L1 | 26 | 41 | 0.796 |

Features L1 removes (coefficient exactly zero): `order_month`, `order_dayofweek`, `is_weekend`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `actual_delivery_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `distance_band_2-4km`, `distance_band_4-6km`, `segment_0`, `segment_1`.

Features L1 keeps, largest absolute coefficient first: `delay_min` (+1.024), `restaurant_rating` (-0.416), `distance_band_9km+` (+0.138), `payment_mode_UPI` (-0.129), `items_count` (+0.120), `orders_last_90d` (-0.068), `distance_band_6-9km` (-0.045), `cuisine_category_Fast Food` (+0.031), `avg_order_value_inr` (+0.021), `order_hour` (+0.017), `cuisine_category_Biryani` (-0.016), `cuisine_category_Chinese` (+0.013), `distance_band_0-2km` (+0.010), `cuisine_category_Desserts` (-0.006), `segment_2` (+0.002).

L1 drops columns that repeat information another column already carries (actual_delivery_min, delay_ratio and promised_eta_min overlap with delay_min, and each one-hot group has a redundant level), and its test ROC AUC (0.796) is no lower than L2's (0.792).

Random forest (untuned, 300 trees) out-of-bag score: **0.9038** (OOB accuracy).

### Top 10 features: impurity importance and permutation importance (test set, scoring=roc_auc, 10 repeats)

| Feature | Impurity importance | Permutation importance (mean ± std) | Real signal? (mean > std) |
|---|---|---|---|
| delay_ratio | 0.1047 | 0.0289 ± 0.0182 | yes |
| delay_min | 0.1033 | 0.0222 ± 0.0186 | yes |
| actual_delivery_min | 0.0883 | 0.0074 ± 0.0093 | no |
| value_per_item | 0.0560 | -0.0060 ± 0.0092 | no |
| order_value_inr | 0.0540 | -0.0044 ± 0.0069 | no |
| avg_order_value_inr | 0.0523 | -0.0028 ± 0.0064 | no |
| customer_tenure_days | 0.0521 | 0.0025 ± 0.0047 | no |
| restaurant_rating | 0.0509 | 0.0169 ± 0.0102 | yes |
| delivery_distance_km | 0.0501 | -0.0016 ± 0.0072 | no |
| promised_eta_min | 0.0453 | -0.0079 ± 0.0089 | no |

The top features make business sense: late deliveries (delay_min, delay_ratio, actual_delivery_min) and restaurant quality are the obvious reasons a customer asks for a refund. The value and tenure columns rank high on impurity only because they have many distinct values to split on.

Permutation importance agrees for the delay and rating features. These carry no real signal: `actual_delivery_min`, `value_per_item`, `order_value_inr`, `avg_order_value_inr`, `customer_tenure_days`, `delivery_distance_km`, `promised_eta_min`. Shuffling them on the test set does not lower ROC AUC by more than its own noise (some even raise it slightly), so their high impurity rank comes from having many split points, not from predicting refunds. This table is for reporting only; no feature was chosen from it.

## 8. Fairness check (city_tier, test set, champion at RISK_THRESHOLD)

| Group | Test orders | Positives | Predicted risky (demographic parity) | Recall | Precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 10.9% | 0.448 | 0.435 |
| Tier-2 | 166 | 18 | 19.9% | 0.500 | 0.273 |

| Measure | Absolute gap | Judgement |
|---|---|---|
| Demographic parity (share flagged) | 9.0 pts | not acceptable without a closer look |
| Equalized odds: recall | 0.052 | not acceptable without a closer look |
| Equalized odds: precision | 0.162 | not acceptable without a closer look |

A gap of 0.05 or less is treated as acceptable. Tier-2 orders are flagged more often and with lower precision, so more Tier-2 customers would receive a check that was not needed. Mitigation to try: choose a separate threshold per city tier (or reweight Tier-2 training orders) so that precision and the flagged share are closer, then re-check recall. These gaps are indicative only: Tier-2 has 166 test orders and just 18 positives, so one or two orders change the numbers noticeably.

## 9. Versioning

- `models/model_v1.pkl`: best untuned baseline by CV ROC AUC (Logistic regression).
- `models/model_v2.pkl`: the champion (Tuned random forest).
- `src/predict.py`: `load_model("v1")`, `load_model("v2")`, `predict_one(order_dict)`, `predict_batch(input_csv, output_csv)`. See `models/model_registry.md`.
