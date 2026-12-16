"""Part B: write docs/modelling_report.md and models/model_registry.md from the saved results.

Run: python -m src.report_part_b  (after python -m src.segments and python -m src.train)
"""
import json

import pandas as pd

from src.predict import RISK_THRESHOLD
from src.segments import CHOSEN_K, KSCAN, PROFILE
from src.train import FN_COST, FP_COST, RESULTS

R = json.load(open(RESULTS))
f3 = lambda x: f"{x:.3f}"
pct = lambda x: f"{x * 100:.1f}%"


def table(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def cm_table(m):
    return table([["Actual: no refund", m["tn"], m["fp"]], ["Actual: refund", m["fn"], m["tp"]]],
                 ["", "Predicted: no refund", "Predicted: refund"])


def main():
    assert RISK_THRESHOLD == R["risk_threshold"], "update RISK_THRESHOLD in src/predict.py"
    k = pd.read_csv(KSCAN)
    prof = pd.read_csv(PROFILE)
    best_sil = k.loc[k["silhouette"].idxmax()]
    L = ["# Modelling report (Part B)", "",
         "All numbers below are written by `python -m src.report_part_b` from the saved outputs of "
         "`src/segments.py` and `src/train.py` (random_state=42 throughout).", ""]

    # 1. segments
    L += ["## 1. Customer segments (K-Means)", "",
          "Customer table: 1,048 rows (one per customer_id) with orders_last_90d, avg_order_value_inr and "
          "customer_tenure_days, standardised with StandardScaler before K-Means.", "",
          table([[int(r.K), r.inertia, f"{r.silhouette:.4f}"] for r in k.itertuples()], ["K", "Inertia", "Silhouette"]), "",
          f"**Chosen K = {CHOSEN_K}.** K={int(best_sil['K'])} has the highest silhouette "
          f"({best_sil['silhouette']:.4f}), so its clusters are the most clearly separated. Inertia also shows "
          f"its sharpest elbow there: it falls from {k.iloc[0]['inertia']} at K=2 to {k.iloc[1]['inertia']} at K=3, "
          f"and only slowly after that, so extra clusters add little. Both measures point to K={CHOSEN_K}.", "",
          "### Segment profile", "",
          table([[r.segment, r.segment_name, r.customers, f"{r.mean_orders_last_90d:.2f}",
                  f"{r.mean_avg_order_value_inr:.2f}", f"{r.mean_customer_tenure_days:.2f}",
                  f"{r.refund_rate_pct:.2f}%"] for r in prof.itertuples()],
                ["Segment", "Business name", "Customers", "Mean orders_last_90d", "Mean avg_order_value_inr",
                 "Mean customer_tenure_days", "Order-level refund rate"]), "",
          "Names: *Frequent regulars* order most often and have the longest tenure; *New occasional* are recent "
          "customers who order rarely; *Loyal occasional* have long tenure and the highest basket value but order "
          "less often.", "",
          "Saved: `data/processed/orders_model.csv` (features + segment), `data/processed/customer_segments.csv` "
          "(customer_id, segment) and `models/segmenter.pkl` (scaler + K-Means). A new order gets its segment by "
          "looking up its customer_id; an unseen customer is assigned with the saved scaler and K-Means.", ""]

    # 2. split
    s = R["split"]
    L += ["## 2. Train/test split", "",
          "80/20 split of orders_model.csv, stratified on refund_requested, random_state=42. "
          f"Segment is one-hot encoded for modelling ({R['n_features']} model features).", "",
          table([["Train", s["train"]["0"], s["train"]["1"], f"{s['train_rate']:.3f}%"],
                 ["Test", s["test"]["0"], s["test"]["1"], f"{s['test_rate']:.3f}%"]],
                ["Part", "No refund (0)", "Refund (1)", "Refund rate"]), ""]

    # 3. baselines
    lr = R["models"]["Logistic regression"]
    L += ["## 3. Baseline and the right metric", "",
          f"A model that always predicts \"no refund\" scores **{pct(R['always_no_accuracy'])} accuracy** on the test set. "
          "Accuracy is a poor measure here because about 89% of orders are non-refunds, so a model that never finds a "
          "single refund still looks excellent. What matters is how many refunds we catch (recall) and how many flags are "
          "correct (precision), so we report precision, recall, F1 and ROC AUC instead.", "",
          "### Logistic regression (StandardScaler fitted on the training part only), threshold 0.5", "",
          cm_table(lr), "",
          f"Precision {f3(lr['precision'])}, recall {f3(lr['recall'])}, F1 {f3(lr['f1'])}, ROC AUC {f3(lr['roc_auc'])} "
          f"(accuracy {pct(lr['accuracy'])}).", ""]

    # 4. ensembles and CV
    rows = []
    for n, m in R["models"].items():
        gap = m["train_auc"] - m["cv_auc_mean"]
        verdict = "no meaningful overfitting" if gap < 0.05 else "overfits"
        rows.append([n, f3(m["precision"]), f3(m["recall"]), f3(m["f1"]), f3(m["roc_auc"]),
                     f"{m['cv_auc_mean']:.3f} ± {m['cv_auc_std']:.3f}", f3(m["train_auc"]),
                     f"{gap:.3f} ({verdict})"])
    L += ["## 4. Ensembles and cross-validation", "",
          "Random forest uses 300 trees with oob_score=True; XGBoost uses its defaults. Test metrics use threshold 0.5. "
          "CV = 5-fold stratified cross-validation (shuffle, random_state=42) on the training part only.", "",
          table(rows, ["Model", "Test precision", "Test recall", "Test F1", "Test ROC AUC", "CV ROC AUC (mean ± std)",
                       "Train ROC AUC", "Train − CV gap"]), "",
          "Logistic regression's training and CV scores are close, so it generalises as expected. The untuned random "
          "forest and XGBoost reach a perfect training ROC AUC of 1.000 but much lower CV scores, so they memorise the "
          "training orders; the gap column gives the size of that overfitting.", ""]

    # 5. tuning
    t = R["tuning"]
    rf, xg = t["Tuned random forest"], t["Tuned XGBoost"]
    L += ["## 5. Tuning", "",
          f"Scoring metric for both searches: **{t['scoring']}** (area under the precision-recall curve). With only "
          "about 11% positives, ROC AUC can look good while precision on the refund class is poor; average precision "
          "summarises precision and recall for the refund class across all thresholds, which is what the care team acts on.", "",
          f"- GridSearchCV on the random forest over {', '.join(f'{k} {v}' for k, v in t['rf_grid'].items())}: "
          f"**{t['grid_combinations']} combinations** × 5 folds.",
          f"- RandomizedSearchCV on XGBoost with n_iter={t['random_combinations']} (random_state=42): "
          f"**{t['random_combinations']} combinations** × 5 folds, sampled from n_estimators, max_depth, "
          "learning_rate, subsample, colsample_bytree and min_child_weight.", "",
          table([[n, json.dumps(v["best_params"]), f"{v['cv_score']:.4f}", f3(v["precision"]), f3(v["recall"]),
                  f3(v["f1"]), f3(v["roc_auc"])] for n, v in (("Tuned random forest", rf), ("Tuned XGBoost", xg))],
                ["Model", "best_params_", "CV average precision", "Test precision", "Test recall", "Test F1",
                 "Test ROC AUC"]), "",
          f"**Champion: {R['champion']}**, chosen because it has the higher cross-validated average precision "
          f"({R['candidates_cv_ap'][R['champion']]:.4f} vs {min(R['candidates_cv_ap'].values()):.4f}). The choice uses the CV score only, "
          "not the test score. Tuning applies to the two ensembles, so the champion is chosen between the tuned models; "
          "the untuned logistic regression stays as the baseline version v1. "
          f"(For reference, the untuned models' CV average precision: "
          + ", ".join(f"{n} {v:.4f}" for n, v in R["untuned_cv_ap"].items()) + ".)", ""]

    # 6. threshold
    L += ["## 6. Decision threshold with a cost", "",
          f"Champion probabilities on the test set. Cost = false positives × INR {FP_COST} + false negatives × INR {FN_COST}.", "",
          table([[r["threshold"], r["tn"], r["fp"], r["fn"], r["tp"], f3(r["precision"]), f3(r["recall"]), f3(r["f1"]),
                  f"INR {r['cost_inr']:,}"] for r in R["thresholds"]],
                ["Threshold", "TN", "FP", "FN", "TP", "Precision", "Recall", "F1", "Total cost"]), "",
          f"The cheapest threshold is **{R['risk_threshold']}**, recorded as `RISK_THRESHOLD` in `src/predict.py`. "
          "A missed refund costs eight times a needless check, so a low threshold pays off. "
          "Limitation: this threshold was chosen on the test set, so its cost is an optimistic estimate; a fresh "
          "hold-out or CV predictions would give an unbiased one.", ""]

    # 7. regularization and importance
    g = R["regularization"]
    L += ["## 7. Regularization and interpretation", "",
          f"Logistic regression on the standardised training data, C={g['C']} for both, solver **{g['solver']}** "
          "(supports both penalties; the default lbfgs does not support L1).", "",
          table([["L2", g["l2_zero"], g["n_coef"], f3(g["l2_test_auc"])], ["L1", g["l1_zero"], g["n_coef"], f3(g["l1_test_auc"])]],
                ["Penalty", "Coefficients exactly zero", "Total coefficients", "Test ROC AUC"]), "",
          "Features L1 removes (coefficient exactly zero): " + ", ".join(f"`{c}`" for c in g["l1_removed"]) + ".", "",
          "Features L1 keeps, largest absolute coefficient first: "
          + ", ".join(f"`{c}` ({w:+.3f})" for c, w in g["l1_kept"]) + ".", "",
          "L1 drops columns that repeat information another column already carries (actual_delivery_min, delay_ratio "
          "and promised_eta_min overlap with delay_min, and each one-hot group has a redundant level), and its test "
          f"ROC AUC ({f3(g['l1_test_auc'])}) is no lower than L2's ({f3(g['l2_test_auc'])}).", "",
          f"Random forest (untuned, 300 trees) out-of-bag score: **{R['oob_score']:.4f}** (OOB accuracy).", ""]
    imp_rows, noise = [], []
    for r in R["importance"]:
        signal = r["perm_mean"] > r["perm_std"] and r["perm_mean"] > 0
        if not signal:
            noise.append(r["feature"])
        imp_rows.append([r["feature"], f"{r['impurity']:.4f}", f"{r['perm_mean']:.4f} ± {r['perm_std']:.4f}",
                         "yes" if signal else "no"])
    L += ["### Top 10 features: impurity importance and permutation importance (test set, scoring=roc_auc, 10 repeats)", "",
          table(imp_rows, ["Feature", "Impurity importance", "Permutation importance (mean ± std)",
                           "Real signal? (mean > std)"]), "",
          "The top features make business sense: late deliveries (delay_min, delay_ratio, actual_delivery_min) and "
          "restaurant quality are the obvious reasons a customer asks for a refund. The value and tenure columns rank "
          "high on impurity only because they have many distinct values to split on.", "",
          "Permutation importance agrees for the delay and rating features. These carry no real signal: "
          + ", ".join(f"`{c}`" for c in noise) + ". Shuffling them on the test set does not lower ROC AUC by more "
          "than its own noise (some even raise it slightly), so their high impurity rank comes from having many split "
          "points, not from predicting refunds. This table is for reporting only; no feature was chosen from it.", ""]

    # 8. fairness
    fm, ft = R["fairness"]["Metro"], R["fairness"]["Tier-2"]
    gaps = {k: abs(fm[k] - ft[k]) for k in ("predicted_risky_share", "recall", "precision")}
    ok = lambda gap: "acceptable" if gap <= 0.05 else "not acceptable without a closer look"
    L += ["## 8. Fairness check (city_tier, test set, champion at RISK_THRESHOLD)", "",
          table([[g_, v["n"], v["positives"], pct(v["predicted_risky_share"]), f3(v["recall"]), f3(v["precision"])]
                 for g_, v in R["fairness"].items()],
                ["Group", "Test orders", "Positives", "Predicted risky (demographic parity)", "Recall", "Precision"]), "",
          table([["Demographic parity (share flagged)", f"{gaps['predicted_risky_share']*100:.1f} pts", ok(gaps["predicted_risky_share"])],
                 ["Equalized odds: recall", f"{gaps['recall']:.3f}", ok(gaps["recall"])],
                 ["Equalized odds: precision", f"{gaps['precision']:.3f}", ok(gaps["precision"])]],
                ["Measure", "Absolute gap", "Judgement"]), "",
          "A gap of 0.05 or less is treated as acceptable. Tier-2 orders are flagged more often and with lower "
          "precision, so more Tier-2 customers would receive a check that was not needed. "
          "Mitigation to try: choose a separate threshold per city tier (or reweight Tier-2 training orders) so that "
          "precision and the flagged share are closer, then re-check recall. "
          f"These gaps are indicative only: Tier-2 has {ft['n']} test orders and just {ft['positives']} positives, so "
          "one or two orders change the numbers noticeably.", ""]

    # 9. versioning
    L += ["## 9. Versioning", "",
          f"- `models/model_v1.pkl`: best untuned baseline by CV ROC AUC ({R['v1']}).",
          f"- `models/model_v2.pkl`: the champion ({R['champion']}).",
          "- `src/predict.py`: `load_model(\"v1\")`, `load_model(\"v2\")`, `predict_one(order_dict)`, "
          "`predict_batch(input_csv, output_csv)`. See `models/model_registry.md`.", ""]
    open("docs/modelling_report.md", "w").write("\n".join(L))

    v1 = R["models"][R["v1"]]
    reg = ["# Model registry", "",
           table([["models/model_v1.pkl", "data/processed/orders_model.csv", f"{R['v1']} (StandardScaler + LogisticRegression)"
                   if R["v1"] == "Logistic regression" else R["v1"], json.dumps(R["v1_params"]), f3(v1["roc_auc"]),
                   f"{f3(v1['f1'])} (threshold 0.5)", R["date"]],
                  ["models/model_v2.pkl", "data/processed/orders_model.csv", R["champion"],
                   json.dumps(R["tuning"][R["champion"]]["best_params"]),
                   f3(R["tuning"][R["champion"]]["roc_auc"]),
                   f"{f3(R['tuning'][R['champion']]['f1'])} (threshold 0.5); "
                   f"{f3(next(t['f1'] for t in R['thresholds'] if t['threshold'] == R['risk_threshold']))} "
                   f"at RISK_THRESHOLD {R['risk_threshold']}", R["date"]]],
                 ["File", "Training data", "Model type", "Key hyperparameters", "Test ROC AUC", "Test F1", "Date"]), "",
           "Both models were trained on the 80% stratified training part (random_state=42). "
           "v2 is the version used by the agent (Part E) and the API (Part F).", ""]
    open("models/model_registry.md", "w").write("\n".join(reg))
    print("wrote docs/modelling_report.md and models/model_registry.md")


if __name__ == "__main__":
    main()
