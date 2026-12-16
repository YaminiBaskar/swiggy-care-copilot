# Text report (Part C)

Numbers below are written by `python -m src.report_part_c` from the outputs of `python -m src.train_text`.

## 1. Text cleaning

`clean_text(s)` lowercases; removes web addresses, user mentions, order references (`order #ORD000123`, `ORD` + 6 digits) and hashtags with regular expressions; removes punctuation and digits; and splits into words. `preprocess(s)` also removes scikit-learn's English stop words and applies the NLTK Porter stemmer.

Check over all 900 tickets: 0 tokens contain anything other than letters.

| Original ticket | clean_text | preprocess |
|---|---|---|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent | card charg app say payment pend urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| MONEY GOT DEBITED FROM MY ACCOUNT BUT THE ORDER WAS NOT CONFIRMED, ALSO FOOD QUALITY WAS TERRIBLE, KINDLY RESOLVE | money got debited from my account but the order was not confirmed also food quality was terrible kindly resolve | money got debit account order confirm food qualiti terribl kindli resolv |

### Stemming versus lemmatization

| Word in this corpus | Porter stem (chosen) | WordNet lemma (as a verb) |
|---|---|---|
| delivered | deliv | deliver |
| charged | charg | charge |
| promised | promis | promise |

I chose **stemming**. The tokens only feed a classifier, so it does not matter that a stem such as `deliv` is not a real word; what matters is that word forms such as refund, refunds and refunded collapse to one feature (`refund`), giving the classifier fewer, stronger features. Stemming also needs no part-of-speech tags or downloaded dictionary, so it is fast and works the same on every machine, which suits a live routing step.

## 2. Bag of Words and TF-IDF

Built over all 900 preprocessed tickets (descriptive statistics only; the classifier's vectoriser is fitted on the training tickets alone).

| Matrix | Vocabulary size | Shape | Zero cells |
|---|---|---|---|
| Bag of Words | 170 | 900 × 170 | 96.13% |
| TF-IDF | 170 | 900 × 170 | 96.13% |

Both matrices have the same zero cells: TF-IDF only reweights the counts that are already non-zero.

### tfidf_manual worked example

Ticket T0545 (row 0): "I was promised a refund but nothing has come back to my account, very disappointed!!!"

Preprocessed tokens (5): `promis refund come account disappoint`

- tf(refund) = count / total terms = 1 / 5 = **0.200000**
- Documents containing `refund`: 129 of N = 900
- idf(refund) = ln(N / df) = ln(900 / 129) = ln(6.976744) = **1.942582**
- tf-idf = 0.200000 × 1.942582 = **0.388516**
- `tfidf_manual(corpus, 0, 'refund')` returns **0.388516** (matches).

Five highest-scoring terms of this ticket under `tfidf_manual`:

| Term | tfidf_manual |
|---|---|
| come | 0.716704 |
| promis | 0.562682 |
| account | 0.522548 |
| disappoint | 0.507943 |
| refund | 0.388516 |

## 3. Class balance

| Category | Tickets |
|---|---|
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

The classes are perfectly balanced, so macro-F1 and accuracy tell a similar story.

## 4. Classifier 1: TF-IDF + logistic regression

80/20 split, stratified on category, random_state=42 (720 train, 180 test, 30 per class). The TfidfVectorizer uses `preprocess` as its tokenizer and is fitted on the training tickets only (inside a Pipeline). Saved to `models/ticket_tfidf_v1.pkl`.

| Category | Precision | Recall | F1 | Test tickets |
|---|---|---|---|---|
| app_or_account | 0.903 | 0.933 | 0.918 | 30 |
| food_quality | 1.000 | 0.933 | 0.966 | 30 |
| late_delivery | 0.935 | 0.967 | 0.951 | 30 |
| payment_failure | 0.938 | 1.000 | 0.968 | 30 |
| refund_status | 1.000 | 0.900 | 0.947 | 30 |
| wrong_or_missing_item | 0.935 | 0.967 | 0.951 | 30 |

**Macro-F1: 0.9500**

Confusion matrix (rows = true category, columns = predicted):

| True \ Predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item | Row total |
|---|---|---|---|---|---|---|---|
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 | 30 |
| food_quality | 1 | 28 | 0 | 0 | 0 | 1 | 30 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 | 30 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 | 30 |

## 5. Classifier 2: sentence embeddings + PyTorch network

Tickets are lightly cleaned (`clean_text`, no stop-word removal or stemming) and encoded with all-MiniLM-L6-v2. The code asserts the embedding matrix has 384 columns.

- Network: Linear(384 → 128) → ReLU → Dropout(0.3) → Linear(128 → 6), raw logits.
- Loss: `nn.CrossEntropyLoss` on raw logits and integer class indices.
- Optimiser: Adam, learning rate 0.001; 200 full-batch epochs; torch.manual_seed(42).
- Loop order each epoch: zero_grad → forward → loss → backward → step.
- Regularization: **dropout 0.3**. With only 720 training tickets and 384 inputs the network can memorise easily; dropout randomly switches off hidden units during training so it cannot rely on a few of them.
- Evaluation: `net.eval()` inside `torch.no_grad()`, so dropout is off and no gradients are updated.
- Weights saved to `models/ticket_mlp_v1.pt`.

Training loss every 10 epochs:

| Epoch | Training loss |
|---|---|
| 10 | 1.6915 |
| 20 | 1.5239 |
| 30 | 1.3012 |
| 40 | 1.0489 |
| 50 | 0.7924 |
| 60 | 0.5848 |
| 70 | 0.4274 |
| 80 | 0.3352 |
| 90 | 0.2650 |
| 100 | 0.2187 |
| 110 | 0.1934 |
| 120 | 0.1670 |
| 130 | 0.1462 |
| 140 | 0.1369 |
| 150 | 0.1265 |
| 160 | 0.0963 |
| 170 | 0.0968 |
| 180 | 0.0876 |
| 190 | 0.0781 |
| 200 | 0.0750 |

| Category | Precision | Recall | F1 | Test tickets |
|---|---|---|---|---|
| app_or_account | 0.938 | 1.000 | 0.968 | 30 |
| food_quality | 1.000 | 0.967 | 0.983 | 30 |
| late_delivery | 1.000 | 0.967 | 0.983 | 30 |
| payment_failure | 1.000 | 1.000 | 1.000 | 30 |
| refund_status | 0.966 | 0.933 | 0.949 | 30 |
| wrong_or_missing_item | 0.968 | 1.000 | 0.984 | 30 |

**Macro-F1: 0.9778**

Confusion matrix (rows = true category, columns = predicted):

| True \ Predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item | Row total |
|---|---|---|---|---|---|---|---|
| app_or_account | 30 | 0 | 0 | 0 | 0 | 0 | 30 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 | 30 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| refund_status | 1 | 0 | 0 | 0 | 28 | 1 | 30 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 | 30 |

Training accuracy 0.990 vs test accuracy 0.978 (gap 0.012). The loss falls steadily and flattens, so the network has learned the training tickets. The small train-test gap shows it is not overfitting badly; dropout keeps it general.

## 6. Comparison, errors and routing choice

| Measure | TF-IDF + logistic regression | MiniLM + MLP |
|---|---|---|
| Macro-F1 | 0.9500 | 0.9778 |
| F1: app_or_account | 0.918 | 0.968 |
| F1: food_quality | 0.966 | 0.983 |
| F1: late_delivery | 0.951 | 0.983 |
| F1: payment_failure | 0.968 | 1.000 |
| F1: refund_status | 0.947 | 0.949 |
| F1: wrong_or_missing_item | 0.951 | 0.984 |

### Misclassified test tickets (the better classifier's errors first)

| Ticket | True | Predicted | Classifier | Other classifier right? | Likely cause |
|---|---|---|---|---|---|
| Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | MiniLM + MLP | no | Second, distracting complaint: the clause after "also" belongs to another category and pulled the prediction towards it. |
| cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | MiniLM + MLP | no | Second, distracting complaint: the clause after "also" belongs to another category and pulled the prediction towards it. |
| The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | MiniLM + MLP | yes | Second, distracting complaint: the clause after "also" belongs to another category and pulled the prediction towards it. |
| the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | MiniLM + MLP | no | Second, distracting complaint: the clause after "also" belongs to another category and pulled the prediction towards it. |
| refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | TF-IDF + logistic regression | yes | Second, distracting complaint: the clause after "also" belongs to another category and pulled the prediction towards it. |
| MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | TF-IDF + logistic regression | yes | Second, distracting complaint: the clause after "also" belongs to another category and pulled the prediction towards it. |
| FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART | food_quality | app_or_account | TF-IDF + logistic regression | yes | Second, distracting complaint: the clause after "also" belongs to another category and pulled the prediction towards it. |
| kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck | app_or_account | late_delivery | TF-IDF + logistic regression | yes | Second, distracting complaint: the clause after "also" belongs to another category and pulled the prediction towards it. |

**Routing classifier for Parts E and F: MiniLM + MLP**, because it has the higher test macro-F1. It reads the meaning of the whole sentence, which helps with paraphrased complaints. TF-IDF + logistic regression is kept for comparison. Limitation: this choice was made on the test set, so its score is a slightly optimistic estimate.

`classify_ticket(text)` in `src/text.py` returns `(category, confidence)` with the chosen classifier (the choice is stored in `models/ticket_router.json`).
