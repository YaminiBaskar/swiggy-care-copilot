"""Part C: Bag of Words / TF-IDF, classifier 1 (TF-IDF + logistic regression),
classifier 2 (MiniLM embeddings + PyTorch MLP), comparison and routing choice.

Run: python -m src.train_text
Writes models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt, models/ticket_router.json,
data/processed/ticket_embeddings.npy and models/part_c_results.json.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.text import (CATEGORIES, EMBEDDINGS, MLP_MODEL, ROUTER, TFIDF_MODEL, TICKETS, build_mlp,
                      clean_text, embed, light_clean, preprocess, tfidf_manual)

RESULTS = "models/part_c_results.json"
SEED = 42
LR, WEIGHT_DECAY, EPOCHS, DROPOUT = 1e-3, 0.0, 200, 0.3


def per_class(y_true, y_pred):
    rep = classification_report(y_true, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0)
    return {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in CATEGORIES}


def main():
    t = pd.read_csv(TICKETS)
    R = {}

    # 1. cleaning examples
    R["examples"] = [{"original": s, "clean": " ".join(clean_text(s)), "preprocessed": " ".join(preprocess(s))}
                     for s in t["ticket_text"].iloc[[0, 1, 2, 3, 5]]]
    all_clean = [clean_text(s) for s in t["ticket_text"]]
    bad = [w for toks in all_clean for w in toks if not w.isalpha()]
    R["clean_check"] = {"tickets": len(all_clean), "tokens_not_letters": len(bad)}

    # 2. Bag of Words and TF-IDF over all preprocessed tickets (descriptive statistics only)
    corpus = [preprocess(s) for s in t["ticket_text"]]
    joined = [" ".join(d) for d in corpus]
    bow = CountVectorizer(token_pattern=r"\S+").fit_transform(joined)
    tfm = TfidfVectorizer(token_pattern=r"\S+").fit_transform(joined)
    R["matrices"] = {"vocab": bow.shape[1], "bow_shape": list(bow.shape), "tfidf_shape": list(tfm.shape),
                     "bow_zero_pct": 100 * (1 - bow.nnz / np.prod(bow.shape)),
                     "tfidf_zero_pct": 100 * (1 - tfm.nnz / np.prod(tfm.shape))}

    # tfidf_manual worked example: first ticket containing the stem "refund"
    idx = next(i for i, d in enumerate(corpus) if "refund" in d)
    doc = corpus[idx]
    df = sum(1 for d in corpus if "refund" in d)
    vocab = sorted(set(doc))
    top = sorted(((w, tfidf_manual(corpus, idx, w)) for w in vocab), key=lambda x: -x[1])[:5]
    R["manual"] = {"index": idx, "ticket_id": t["ticket_id"].iloc[idx], "text": t["ticket_text"].iloc[idx],
                   "tokens": doc, "term": "refund", "count": doc.count("refund"), "total": len(doc),
                   "N": len(corpus), "df": df, "value": tfidf_manual(corpus, idx, "refund"),
                   "top5": [[w, v] for w, v in top]}

    # 3. class balance
    R["balance"] = t["category"].value_counts().sort_index().to_dict()

    # 4. classifier 1: TF-IDF (fitted on train only, inside the pipeline) + logistic regression
    idx_tr, idx_te = train_test_split(np.arange(len(t)), test_size=0.2, stratify=t["category"], random_state=SEED)
    X_tr, X_te = t["ticket_text"].iloc[idx_tr], t["ticket_text"].iloc[idx_te]
    y_tr, y_te = t["category"].iloc[idx_tr].values, t["category"].iloc[idx_te].values
    clf1 = Pipeline([("tfidf", TfidfVectorizer(tokenizer=preprocess, lowercase=False, token_pattern=None)),
                     ("model", LogisticRegression(max_iter=5000, random_state=SEED))]).fit(X_tr, y_tr)
    joblib.dump(clf1, TFIDF_MODEL)
    p1 = clf1.predict(X_te)
    R["clf1"] = {"per_class": per_class(y_te, p1), "macro_f1": f1_score(y_te, p1, average="macro"),
                 "cm": confusion_matrix(y_te, p1, labels=CATEGORIES).tolist()}
    assert R["clf1"]["macro_f1"] >= 0.85, "classifier 1 must reach macro-F1 >= 0.85"

    # 5. classifier 2: MiniLM embeddings + PyTorch MLP
    if os.path.exists(EMBEDDINGS):
        E = np.load(EMBEDDINGS)
    else:
        E = embed(t["ticket_text"].tolist())
        np.save(EMBEDDINGS, E)
    assert E.shape == (len(t), 384), "embedding matrix must have 384 columns"
    to_idx = {c: i for i, c in enumerate(CATEGORIES)}
    Xtr = torch.tensor(E[idx_tr], dtype=torch.float32)
    Xte = torch.tensor(E[idx_te], dtype=torch.float32)
    ytr = torch.tensor([to_idx[c] for c in y_tr], dtype=torch.long)
    torch.manual_seed(SEED)
    net = build_mlp(dropout=DROPOUT)
    loss_fn = nn.CrossEntropyLoss()  # raw logits + integer class indices
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    losses = []
    net.train()
    for epoch in range(1, EPOCHS + 1):
        opt.zero_grad()                 # 1. clear gradients
        logits = net(Xtr)               # 2. forward pass
        loss = loss_fn(logits, ytr)     # 3. loss
        loss.backward()                 # 4. backward pass
        opt.step()                      # 5. parameter update
        if epoch % 10 == 0:
            losses.append([epoch, loss.item()])
    torch.save(net.state_dict(), MLP_MODEL)
    net.eval()
    with torch.no_grad():
        p2 = [CATEGORIES[i] for i in net(Xte).argmax(1).tolist()]
        train_acc = (net(Xtr).argmax(1) == ytr).float().mean().item()
    R["clf2"] = {"per_class": per_class(y_te, p2), "macro_f1": f1_score(y_te, p2, average="macro"),
                 "cm": confusion_matrix(y_te, p2, labels=CATEGORIES).tolist(), "losses": losses,
                 "train_acc": train_acc, "test_acc": float(np.mean(np.array(p2) == y_te)),
                 "lr": LR, "epochs": EPOCHS, "dropout": DROPOUT, "hidden": 128}

    # 6. compare, errors, routing choice (made on the test set; stated as a limitation in the report)
    better = "tfidf" if R["clf1"]["macro_f1"] >= R["clf2"]["macro_f1"] else "mlp"
    preds = {"tfidf": p1, "mlp": np.array(p2)}
    names = {"tfidf": "TF-IDF + logistic regression", "mlp": "MiniLM + MLP"}
    errors = []
    for k in [better, "mlp" if better == "tfidf" else "tfidf"]:
        for j in np.where(preds[k] != y_te)[0]:
            if len(errors) >= 8 or any(e["ticket_id"] == t["ticket_id"].iloc[idx_te[j]] for e in errors):
                continue
            errors.append({"ticket_id": t["ticket_id"].iloc[idx_te[j]], "text": X_te.iloc[j], "true": y_te[j],
                           "pred": preds[k][j], "classifier": names[k],
                           "other_correct": bool(preds["mlp" if k == "tfidf" else "tfidf"][j] == y_te[j])})
    R["errors"] = errors
    R["chosen"] = better
    with open(ROUTER, "w") as f:
        json.dump({"chosen": better, "name": names[better]}, f, indent=2)
    with open(RESULTS, "w") as f:
        json.dump(R, f, indent=2, default=float)
    print(f"clf1 macro-F1 {R['clf1']['macro_f1']:.4f} | clf2 macro-F1 {R['clf2']['macro_f1']:.4f} | router: {better}")


if __name__ == "__main__":
    main()
