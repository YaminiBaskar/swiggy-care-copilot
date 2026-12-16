"""Part B: split, baselines, ensembles, cross-validation, tuning, threshold, regularization,
importance, fairness and versioning of the refund-risk model.

Run: python -m src.train  (after python -m src.segments)
Writes models/model_v1.pkl, models/model_v2.pkl and models/part_b_results.json.
"""
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import DISTANCE_LABELS
from src.segments import CHOSEN_K, ORDERS_MODEL

TARGET = "refund_requested"
ID_COLS = ["order_id", "customer_id"]
RESULTS = "models/part_b_results.json"
SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
TUNING_SCORING = "average_precision"  # precision-recall AUC: focuses on the rare refund class
FP_COST, FN_COST = 15, 120  # INR
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]


def make_X(df):
    """Model matrix: drop ids and target, one-hot distance_band and segment with fixed levels."""
    X = df.drop(columns=[c for c in ID_COLS + [TARGET] if c in df.columns]).copy()
    for v in DISTANCE_LABELS:
        X[f"distance_band_{v}"] = (X["distance_band"] == v).astype(int)
    for s in range(CHOSEN_K):
        X[f"segment_{s}"] = (X["segment"].astype(int) == s).astype(int)
    return X.drop(columns=["distance_band", "segment"]).astype(float)


def split(df):
    """Stratified 80/20 split with random_state=42."""
    X, y = make_X(df), df[TARGET].astype(int)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def metrics(y, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def lr_pipe(**kw):
    return Pipeline([("scaler", StandardScaler()),
                     ("model", LogisticRegression(max_iter=5000, random_state=SEED, **kw))])


def rf_model(**kw):
    return RandomForestClassifier(n_estimators=300, oob_score=True, random_state=SEED, n_jobs=-1, **kw)


def xgb_model(**kw):
    from xgboost import XGBClassifier  # imported here so predict/agent code never needs libomp
    return XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=-1, **kw)


def main():
    R = {"date": str(date.today())}
    df = pd.read_csv(ORDERS_MODEL)
    X_tr, X_te, y_tr, y_te = split(df)
    R["split"] = {"train": y_tr.value_counts().sort_index().to_dict(),
                  "test": y_te.value_counts().sort_index().to_dict(),
                  "train_rate": y_tr.mean() * 100, "test_rate": y_te.mean() * 100}
    R["n_features"] = X_tr.shape[1]

    # 3. baselines
    dummy = DummyClassifier(strategy="constant", constant=0).fit(X_tr, y_tr)
    R["always_no_accuracy"] = accuracy_score(y_te, dummy.predict(X_te))

    # 3-4. three models, test metrics and 5-fold CV ROC AUC on the training part
    models = {"Logistic regression": lr_pipe(), "Random forest": rf_model(), "XGBoost": xgb_model()}
    R["models"] = {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        cv = cross_val_score(m, X_tr, y_tr, cv=CV, scoring="roc_auc")
        cv_ap = cross_val_score(m, X_tr, y_tr, cv=CV, scoring=TUNING_SCORING)
        R["models"][name] = {**metrics(y_te, m.predict_proba(X_te)[:, 1]),
                             "cv_auc_mean": cv.mean(), "cv_auc_std": cv.std(),
                             "cv_ap_mean": cv_ap.mean(),
                             "train_auc": roc_auc_score(y_tr, m.predict_proba(X_tr)[:, 1])}
    R["models"]["Logistic regression"]["accuracy"] = accuracy_score(
        y_te, models["Logistic regression"].predict(X_te))

    # 5. tuning (scoring: average precision, 5-fold CV on train only)
    rf_grid = {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5, 1.0]}
    gs = GridSearchCV(rf_model(), rf_grid, cv=CV, scoring=TUNING_SCORING, n_jobs=1).fit(X_tr, y_tr)
    xgb_space = {"n_estimators": randint(100, 600), "max_depth": randint(2, 7),
                 "learning_rate": uniform(0.01, 0.2), "subsample": uniform(0.6, 0.4),
                 "colsample_bytree": uniform(0.6, 0.4), "min_child_weight": randint(1, 10)}
    rs = RandomizedSearchCV(xgb_model(), xgb_space, n_iter=25, cv=CV, scoring=TUNING_SCORING,
                            random_state=SEED, n_jobs=1).fit(X_tr, y_tr)
    tuned = {"Tuned random forest": gs, "Tuned XGBoost": rs}
    R["tuning"] = {
        "scoring": TUNING_SCORING,
        "grid_combinations": int(np.prod([len(v) for v in rf_grid.values()])),
        "random_combinations": rs.n_iter,
        "rf_grid": {k: [str(x) for x in v] for k, v in rf_grid.items()},
    }
    for name, s in tuned.items():
        best = s.best_estimator_
        R["tuning"][name] = {"best_params": {k: (round(v, 4) if isinstance(v, float) else v)
                                             for k, v in s.best_params_.items()},
                             "cv_score": s.best_score_,
                             **metrics(y_te, best.predict_proba(X_te)[:, 1])}

    # champion: the tuned model with the higher cross-validated average precision (never test score)
    cands = {n: R["tuning"][n]["cv_score"] for n in tuned}
    R["candidates_cv_ap"] = cands
    R["untuned_cv_ap"] = {n: R["models"][n]["cv_ap_mean"] for n in models}
    champ_name = max(cands, key=cands.get)
    champ = tuned[champ_name].best_estimator_
    R["champion"] = champ_name

    # 6. threshold table with cost (decided on the test set; limitation stated in the report)
    proba = champ.predict_proba(X_te)[:, 1]
    R["thresholds"] = []
    for t in THRESHOLDS:
        m = metrics(y_te, proba, t)
        m["threshold"] = t
        m["cost_inr"] = m["fp"] * FP_COST + m["fn"] * FN_COST
        R["thresholds"].append(m)
    best_t = min(R["thresholds"], key=lambda r: (r["cost_inr"], -r["threshold"]))
    R["risk_threshold"] = best_t["threshold"]

    # 7. L1 vs L2 (C=0.1 each, saga solver, standardised features fitted on train)
    sc = StandardScaler().fit(X_tr)
    Xs = sc.transform(X_tr)
    l2 = LogisticRegression(l1_ratio=0, C=0.1, solver="saga", max_iter=20000, random_state=SEED).fit(Xs, y_tr)
    l1 = LogisticRegression(l1_ratio=1, C=0.1, solver="saga", max_iter=20000, random_state=SEED).fit(Xs, y_tr)
    cols = list(X_tr.columns)
    R["regularization"] = {
        "C": 0.1, "solver": "saga",
        "l2_zero": int((l2.coef_ == 0).sum()), "l1_zero": int((l1.coef_ == 0).sum()),
        "n_coef": len(cols),
        "l1_removed": [c for c, w in zip(cols, l1.coef_[0]) if w == 0],
        "l1_kept": sorted([(c, float(w)) for c, w in zip(cols, l1.coef_[0]) if w != 0], key=lambda x: -abs(x[1])),
        "l1_test_auc": roc_auc_score(y_te, l1.predict_proba(sc.transform(X_te))[:, 1]),
        "l2_test_auc": roc_auc_score(y_te, l2.predict_proba(sc.transform(X_te))[:, 1]),
    }

    # 7. random forest OOB, impurity and permutation importance (reporting only)
    rf = models["Random forest"]
    imp = pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=False).head(10)
    perm = permutation_importance(rf, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=1)
    perm_s = pd.Series(perm.importances_mean, index=cols)
    perm_sd = pd.Series(perm.importances_std, index=cols)
    R["oob_score"] = rf.oob_score_
    R["importance"] = [{"feature": f, "impurity": imp[f], "perm_mean": perm_s[f], "perm_std": perm_sd[f]}
                       for f in imp.index]

    # 8. fairness on the test set, champion at RISK_THRESHOLD
    pred = (proba >= R["risk_threshold"]).astype(int)
    R["fairness"] = {}
    for g, mask in {"Metro": X_te["city_tier_Metro"] == 1, "Tier-2": X_te["city_tier_Tier-2"] == 1}.items():
        yt, yp = y_te[mask], pred[mask.values]
        R["fairness"][g] = {"n": int(mask.sum()), "positives": int(yt.sum()),
                            "predicted_risky_share": yp.mean(),
                            "recall": recall_score(yt, yp), "precision": precision_score(yt, yp, zero_division=0)}

    # 9. versioning: v1 = best untuned baseline by CV ROC AUC, v2 = champion
    v1_name = max(models, key=lambda n: R["models"][n]["cv_auc_mean"])
    R["v1"] = v1_name
    joblib.dump({"model": models[v1_name], "name": v1_name, "columns": cols}, "models/model_v1.pkl")
    joblib.dump({"model": champ, "name": champ_name, "columns": cols}, "models/model_v2.pkl")
    R["v1_params"] = {k: str(v) for k, v in (models[v1_name].get_params().items()
                                             if v1_name != "Logistic regression" else
                                             models[v1_name].named_steps["model"].get_params().items())
                      if k in ("n_estimators", "max_depth", "learning_rate", "C", "min_samples_leaf")}

    with open(RESULTS, "w") as f:
        json.dump(R, f, indent=2, default=float)
    print("champion:", champ_name, "| v1:", v1_name, "| RISK_THRESHOLD:", R["risk_threshold"])
    return R


if __name__ == "__main__":
    main()
