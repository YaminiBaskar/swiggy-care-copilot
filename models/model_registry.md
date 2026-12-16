# Model registry

| File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|
| models/model_v1.pkl | data/processed/orders_model.csv | Logistic regression (StandardScaler + LogisticRegression) | {"C": "1.0"} | 0.793 | 0.343 (threshold 0.5) | 2026-12-16 |
| models/model_v2.pkl | data/processed/orders_model.csv | Tuned random forest | {"max_depth": 4, "max_features": 0.5, "min_samples_leaf": 20} | 0.790 | 0.300 (threshold 0.5); 0.417 at RISK_THRESHOLD 0.2 | 2026-12-16 |

Both models were trained on the 80% stratified training part (random_state=42). v2 is the version used by the agent (Part E) and the API (Part F).
