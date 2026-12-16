"""Part C: ticket text cleaning, TF-IDF, sentence embeddings and the routing classifier."""
import json
import math
import re
from collections import Counter

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TICKETS = "data/raw/tickets.csv"
EMBEDDINGS = "data/processed/ticket_embeddings.npy"
TFIDF_MODEL = "models/ticket_tfidf_v1.pkl"
MLP_MODEL = "models/ticket_mlp_v1.pt"
ROUTER = "models/ticket_router.json"  # which classifier classify_ticket uses (written by src.train_text)
EMBED_MODEL = "all-MiniLM-L6-v2"
CATEGORIES = ["app_or_account", "food_quality", "late_delivery", "payment_failure",
              "refund_status", "wrong_or_missing_item"]

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"@\w+")
ORDER_RE = re.compile(r"(?:order\s*)?#?\bord\d{6}\b")
HASHTAG_RE = re.compile(r"#\w+")
NON_LETTER_RE = re.compile(r"[^a-z\s]")  # punctuation and digits

_stemmer = PorterStemmer()


def clean_text(s):
    """Lowercase; remove web addresses, mentions, order references and hashtags;
    remove punctuation and digits; tokenise into words. Returns a list of tokens."""
    s = str(s).lower()
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = ORDER_RE.sub(" ", s)
    s = HASHTAG_RE.sub(" ", s)
    s = NON_LETTER_RE.sub(" ", s)
    return s.split()


def preprocess(s):
    """clean_text, then remove English stop words (scikit-learn list) and apply Porter stemming."""
    return [_stemmer.stem(w) for w in clean_text(s) if w not in ENGLISH_STOP_WORDS]


def light_clean(s):
    """Lightly cleaned text for sentence embeddings: clean_text joined back, no stop-word removal or stemming."""
    return " ".join(clean_text(s))


def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of `term` in corpus[doc_index]. corpus is a list of token lists.
    tf = count of term in the document / total terms in the document
    idf = log(total documents / documents containing the term)   (natural log)"""
    doc = corpus[doc_index]
    tf = Counter(doc)[term] / len(doc)
    df = sum(1 for d in corpus if term in d)
    idf = math.log(len(corpus) / df) if df else 0.0
    return tf * idf


def embed(texts, batch_size=64, clean=True):
    """Encode texts with all-MiniLM-L6-v2 (downloaded once, then cached locally; runs on CPU).
    clean=True applies light_clean first (tickets); clean=False keeps the text as written
    (policy chunks, queries and memory turns in Parts D and E)."""
    from sentence_transformers import SentenceTransformer
    if "st" not in _cache:
        _cache["st"] = SentenceTransformer(EMBED_MODEL, device="cpu")  # CPU: MPS crashes on macOS 14
    texts = [light_clean(t) for t in texts] if clean else [str(t) for t in texts]
    E = _cache["st"].encode(texts, batch_size=batch_size, show_progress_bar=False)
    assert E.shape[1] == 384, f"expected 384 embedding columns, got {E.shape[1]}"
    return E


def build_mlp(n_in=384, n_hidden=128, n_out=len(CATEGORIES), dropout=0.3):
    """Two linear layers with ReLU between them, dropout for regularization; outputs raw logits."""
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(n_hidden, n_out))


_cache = {}


def classify_ticket(text):
    """Route a ticket: returns (category, confidence) using the classifier chosen in Part C."""
    if "router" not in _cache:
        with open(ROUTER) as f:
            _cache["router"] = json.load(f)["chosen"]
    if _cache["router"] == "tfidf":
        import joblib
        if "tfidf" not in _cache:
            _cache["tfidf"] = joblib.load(TFIDF_MODEL)
        proba = _cache["tfidf"].predict_proba([text])[0]
        classes = list(_cache["tfidf"].classes_)
    else:
        import torch
        if "mlp" not in _cache:
            net = build_mlp()
            net.load_state_dict(torch.load(MLP_MODEL))
            net.eval()
            _cache["mlp"] = net
        with torch.no_grad():
            logits = _cache["mlp"](torch.tensor(embed([text]), dtype=torch.float32))
            proba = torch.softmax(logits, dim=1)[0].numpy()
        classes = CATEGORIES
    i = int(proba.argmax())
    return classes[i], float(proba[i])
