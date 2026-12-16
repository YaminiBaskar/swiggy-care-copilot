"""Part D: chunking, embeddings, a plain-file vector store, retrieval and a keyword baseline."""
import json
import math
import os
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.text import clean_text, embed

POLICIES = "data/raw/policies.md"
STORE = "data/processed/policy_store.jsonl"     # one JSON line per section chunk: id, title, text, vector
RAG_CONFIG = "models/rag_config.json"           # MIN_SCORE chosen from evidence by src.report_part_d
CHUNK_SIZE = 200
DEFAULT_MIN_SCORE = 0.30
SECTION_RE = re.compile(r"^## (P\d{2}) - (.+)$", re.M)


def load_handbook(path=POLICIES):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_chunks(text):
    """One chunk per policy section, keeping its policy ID. Returns dicts: id, title, text, start, end."""
    heads = list(SECTION_RE.finditer(text))
    chunks = []
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[h.end():end].strip()
        chunks.append({"id": h.group(1), "title": h.group(2).strip(),
                       "text": f"{h.group(1)} - {h.group(2).strip()}. {body}", "body": body,
                       "start": h.start(), "end": end})
    return chunks


def fixed_chunks(text, size=CHUNK_SIZE):
    """Cut the whole handbook into consecutive chunks of `size` characters (the last one may be shorter)."""
    return [{"id": f"F{i // size:03d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def overlapping_policies(chunk, sections):
    """Policy IDs whose section text overlaps a fixed-size chunk's character span."""
    return [s["id"] for s in sections if chunk["start"] < s["end"] and chunk["end"] > s["start"]]


def cosine_sim(a, b):
    """Cosine similarity from the dot product and the vector magnitudes."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    dot = float(sum(x * y for x, y in zip(a, b)))
    na = math.sqrt(float(sum(x * x for x in a)))
    nb = math.sqrt(float(sum(y * y for y in b)))
    return dot / (na * nb) if na and nb else 0.0


def build_store(chunks, path=None):
    """Embed chunks (raw text) and return store entries; if path is given, persist them as JSON lines."""
    vectors = embed([c["text"] for c in chunks], clean=False)
    assert vectors.shape[1] == 384, "embedding matrix must have 384 columns"
    store = [{**{k: c[k] for k in c}, "vector": v.tolist()} for c, v in zip(chunks, vectors)]
    if path:
        with open(path, "w", encoding="utf-8") as f:
            for e in store:
                f.write(json.dumps({"id": e["id"], "title": e.get("title", ""), "text": e["text"],
                                    "body": e.get("body", e["text"]), "vector": e["vector"]}) + "\n")
    return store


_cache = {}


def load_store(path=STORE):
    """Load the section-chunk store; builds and saves it first if the file does not exist."""
    if path not in _cache:
        if not os.path.exists(path):
            build_store(section_chunks(load_handbook()), path)
        with open(path, encoding="utf-8") as f:
            _cache[path] = [json.loads(line) for line in f]
    return _cache[path]


def retrieve(query, k=3, store=None):
    """Embed the query with the same model, score every chunk by cosine similarity,
    and return the top k as dicts (id, text, score) in descending score order."""
    store = load_store() if store is None else store
    q = embed([query], clean=False)[0]
    scored = [{"id": e["id"], "title": e.get("title", ""), "text": e["text"], "body": e.get("body", e["text"]),
               "score": cosine_sim(q, e["vector"])} for e in store]
    return sorted(scored, key=lambda r: -r["score"])[:k]


def keyword_words(s):
    return {w for w in clean_text(s) if w not in ENGLISH_STOP_WORDS}


def keyword_retrieve(query, chunks, k=3):
    """Keyword baseline: score = number of (lowercased, stop-word-free) query words the chunk contains.
    Chunks that share no word are not returned; ties keep handbook order."""
    q = keyword_words(query)
    scored = [{"id": c["id"], "text": c["text"], "score": len(q & set(clean_text(c["text"])))} for c in chunks]
    return sorted([r for r in scored if r["score"] > 0], key=lambda r: -r["score"])[:k]


def min_score():
    """MIN_SCORE for the sufficiency check, as chosen from evidence in src.report_part_d."""
    if "min_score" not in _cache:
        try:
            with open(RAG_CONFIG) as f:
                _cache["min_score"] = json.load(f)["MIN_SCORE"]
        except FileNotFoundError:
            _cache["min_score"] = DEFAULT_MIN_SCORE
    return _cache["min_score"]
