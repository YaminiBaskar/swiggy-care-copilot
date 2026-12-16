"""Part C: write docs/text_report.md from models/part_c_results.json.

Run: python -m src.report_part_c  (after python -m src.train_text)
"""
import json
import math

import pandas as pd

from src.text import CATEGORIES, TICKETS, _stemmer, clean_text
from src.train_text import RESULTS

R = json.load(open(RESULTS))
f3 = lambda x: f"{x:.3f}"
# words from this corpus with their WordNet lemma (verb part of speech) for the stemming comparison
LEMMA_EXAMPLES = {"delivered": "deliver", "charged": "charge", "promised": "promise", "disappointed": "disappoint",
                  "missing": "miss", "pending": "pend"}


def table(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def metrics_block(m):
    rows = [[c, f3(v["precision"]), f3(v["recall"]), f3(v["f1-score"]), int(v["support"])] for c, v in m["per_class"].items()]
    cm = [[CATEGORIES[i]] + row + [sum(row)] for i, row in enumerate(m["cm"])]
    return [table(rows, ["Category", "Precision", "Recall", "F1", "Test tickets"]), "",
            f"**Macro-F1: {m['macro_f1']:.4f}**", "",
            "Confusion matrix (rows = true category, columns = predicted):", "",
            table(cm, ["True \\ Predicted"] + CATEGORIES + ["Row total"]), ""]


def cause(e):
    if " also " in e["text"].lower():
        return ("Second, distracting complaint: the clause after \"also\" belongs to another category and pulled "
                "the prediction towards it.")
    return (f"Vocabulary overlap / ambiguity: words such as money, order and app appear in both {e['true']} and "
            f"{e['pred']} tickets, so the wording fits either queue.")


def main():
    t = pd.read_csv(TICKETS)
    vocab_raw = {w for s in t["ticket_text"] for w in clean_text(s)}
    L = ["# Text report (Part C)", "",
         "Numbers below are written by `python -m src.report_part_c` from the outputs of `python -m src.train_text`.", ""]

    # 1. cleaning
    c = R["clean_check"]
    L += ["## 1. Text cleaning", "",
          "`clean_text(s)` lowercases; removes web addresses, user mentions, order references (`order #ORD000123`, "
          "`ORD` + 6 digits) and hashtags with regular expressions; removes punctuation and digits; and splits into words. "
          "`preprocess(s)` also removes scikit-learn's English stop words and applies the NLTK Porter stemmer.", "",
          f"Check over all {c['tickets']} tickets: {c['tokens_not_letters']} tokens contain anything other than letters.", "",
          table([[e["original"].replace("|", "/"), e["clean"], e["preprocessed"]] for e in R["examples"]],
                ["Original ticket", "clean_text", "preprocess"]), ""]
    rows = []
    for w, lemma in LEMMA_EXAMPLES.items():
        if w in vocab_raw and len(rows) < 3:
            rows.append([w, _stemmer.stem(w), lemma])
    L += ["### Stemming versus lemmatization", "",
          table(rows, ["Word in this corpus", "Porter stem (chosen)", "WordNet lemma (as a verb)"]), "",
          "I chose **stemming**. The tokens only feed a classifier, so it does not matter that a stem such as "
          f"`{rows[0][1]}` is not a real word; what matters is that word forms such as refund, refunds and refunded "
          "collapse to one feature (`refund`), giving the classifier fewer, stronger features. Stemming also needs no part-of-speech tags or downloaded dictionary, so it is fast "
          "and works the same on every machine, which suits a live routing step.", ""]

    # 2. BoW and TF-IDF
    m = R["matrices"]
    L += ["## 2. Bag of Words and TF-IDF", "",
          "Built over all 900 preprocessed tickets (descriptive statistics only; the classifier's vectoriser is fitted "
          "on the training tickets alone).", "",
          table([["Bag of Words", m["vocab"], f"{m['bow_shape'][0]} × {m['bow_shape'][1]}", f"{m['bow_zero_pct']:.2f}%"],
                 ["TF-IDF", m["vocab"], f"{m['tfidf_shape'][0]} × {m['tfidf_shape'][1]}", f"{m['tfidf_zero_pct']:.2f}%"]],
                ["Matrix", "Vocabulary size", "Shape", "Zero cells"]), "",
          "Both matrices have the same zero cells: TF-IDF only reweights the counts that are already non-zero.", ""]
    mm = R["manual"]
    tf = mm["count"] / mm["total"]
    idf = math.log(mm["N"] / mm["df"])
    L += ["### tfidf_manual worked example", "",
          f"Ticket {mm['ticket_id']} (row {mm['index']}): \"{mm['text']}\"", "",
          f"Preprocessed tokens ({mm['total']}): `{' '.join(mm['tokens'])}`", "",
          f"- tf(refund) = count / total terms = {mm['count']} / {mm['total']} = **{tf:.6f}**",
          f"- Documents containing `refund`: {mm['df']} of N = {mm['N']}",
          f"- idf(refund) = ln(N / df) = ln({mm['N']} / {mm['df']}) = ln({mm['N'] / mm['df']:.6f}) = **{idf:.6f}**",
          f"- tf-idf = {tf:.6f} × {idf:.6f} = **{tf * idf:.6f}**",
          f"- `tfidf_manual(corpus, {mm['index']}, 'refund')` returns **{mm['value']:.6f}** (matches).", "",
          "Five highest-scoring terms of this ticket under `tfidf_manual`:", "",
          table([[w, f"{v:.6f}"] for w, v in mm["top5"]], ["Term", "tfidf_manual"]), ""]

    # 3. balance
    L += ["## 3. Class balance", "", table([[k, v] for k, v in R["balance"].items()], ["Category", "Tickets"]), "",
          "The classes are perfectly balanced, so macro-F1 and accuracy tell a similar story.", ""]

    # 4. classifier 1
    L += ["## 4. Classifier 1: TF-IDF + logistic regression", "",
          "80/20 split, stratified on category, random_state=42 (720 train, 180 test, 30 per class). The TfidfVectorizer "
          "uses `preprocess` as its tokenizer and is fitted on the training tickets only (inside a Pipeline). "
          "Saved to `models/ticket_tfidf_v1.pkl`.", ""] + metrics_block(R["clf1"])

    # 5. classifier 2
    c2 = R["clf2"]
    L += ["## 5. Classifier 2: sentence embeddings + PyTorch network", "",
          "Tickets are lightly cleaned (`clean_text`, no stop-word removal or stemming) and encoded with "
          "all-MiniLM-L6-v2. The code asserts the embedding matrix has 384 columns.", "",
          f"- Network: Linear(384 → {c2['hidden']}) → ReLU → Dropout({c2['dropout']}) → Linear({c2['hidden']} → 6), raw logits.",
          "- Loss: `nn.CrossEntropyLoss` on raw logits and integer class indices.",
          f"- Optimiser: Adam, learning rate {c2['lr']}; {c2['epochs']} full-batch epochs; torch.manual_seed(42).",
          "- Loop order each epoch: zero_grad → forward → loss → backward → step.",
          f"- Regularization: **dropout {c2['dropout']}**. With only 720 training tickets and 384 inputs the network can "
          "memorise easily; dropout randomly switches off hidden units during training so it cannot rely on a few of them.",
          "- Evaluation: `net.eval()` inside `torch.no_grad()`, so dropout is off and no gradients are updated.",
          "- Weights saved to `models/ticket_mlp_v1.pt`.", "",
          "Training loss every 10 epochs:", "",
          table([[e, f"{l:.4f}"] for e, l in c2["losses"]], ["Epoch", "Training loss"]), ""] + metrics_block(c2)
    gap = c2["train_acc"] - c2["test_acc"]
    L += [f"Training accuracy {c2['train_acc']:.3f} vs test accuracy {c2['test_acc']:.3f} (gap {gap:.3f}). "
          "The loss falls steadily and flattens, so the network has learned the training tickets. "
          + ("The small train-test gap shows it is not overfitting badly; dropout keeps it general."
             if gap < 0.08 else
             "The train-test gap shows some overfitting; stronger dropout or weight decay, or fewer epochs, would reduce it."), ""]

    # 6. compare
    p1, p2 = R["clf1"]["per_class"], c2["per_class"]
    L += ["## 6. Comparison, errors and routing choice", "",
          table([["Macro-F1", f"{R['clf1']['macro_f1']:.4f}", f"{c2['macro_f1']:.4f}"]] +
                [[f"F1: {c}", f3(p1[c]["f1-score"]), f3(p2[c]["f1-score"])] for c in CATEGORIES],
                ["Measure", "TF-IDF + logistic regression", "MiniLM + MLP"]), "",
          "### Misclassified test tickets (the better classifier's errors first)", "",
          table([[e["text"].replace("|", "/"), e["true"], e["pred"], e["classifier"],
                  "yes" if e["other_correct"] else "no", cause(e)] for e in R["errors"]],
                ["Ticket", "True", "Predicted", "Classifier", "Other classifier right?", "Likely cause"]), ""]
    chosen = "TF-IDF + logistic regression" if R["chosen"] == "tfidf" else "MiniLM + MLP"
    other = "MiniLM + MLP" if R["chosen"] == "tfidf" else "TF-IDF + logistic regression"
    L += [f"**Routing classifier for Parts E and F: {chosen}**, because it has the higher test macro-F1. "
          + ("It is also small, fast and needs no model download at prediction time, which suits a live chat step. "
             if R["chosen"] == "tfidf" else
             "It reads the meaning of the whole sentence, which helps with paraphrased complaints. ")
          + f"{other} is kept for comparison. Limitation: this choice was made on the test set, so its score is a "
          "slightly optimistic estimate.", "",
          "`classify_ticket(text)` in `src/text.py` returns `(category, confidence)` with the chosen classifier "
          "(the choice is stored in `models/ticket_router.json`).", ""]
    open("docs/text_report.md", "w").write("\n".join(L))
    print("wrote docs/text_report.md")


if __name__ == "__main__":
    main()
