"""Part E: conversation memory with a buffer, key facts, vector recall and a context-window guard."""
import re

from src.rag import cosine_sim
from src.text import embed

MAX_CONTEXT_TOKENS = 150  # tokens approximated as whitespace-separated words
NAME_RE = re.compile(r"\b(?:I am|I'm|My name is|my name is)\s+([A-Z][a-zA-Z]+)")
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+)")
ORDER_RE = re.compile(r"\bORD\d{6}\b")


def n_tokens(text):
    return len(str(text).split())


class Memory:
    """Three parts:
    - buffer: every turn as {"role": "user" or "AI", "text": ...}
    - key_facts: name, city and last order ID (always read with .get and a default)
    - vectors: each user turn embedded with its turn number, searched by recall()."""

    def __init__(self):
        self.buffer = []
        self.key_facts = {}
        self.vectors = []  # {"turn": n, "text": ..., "vector": [...]}
        self.turn = 0
        self.meta_turns = set()  # turns that were memory questions (skipped when recalling content)

    def add_user(self, text):
        """Store a user turn in the buffer and the vector memory, and update the key facts."""
        self.turn += 1
        self.buffer.append({"role": "user", "text": text, "turn": self.turn})
        if str(text).strip():
            self.vectors.append({"turn": self.turn, "text": text, "vector": embed([text], clean=False)[0]})
        m = NAME_RE.search(text)
        if m:
            self.key_facts["name"] = m.group(1)
        m = CITY_RE.search(text)
        if m:
            self.key_facts["city"] = m.group(1)
        ids = ORDER_RE.findall(text)
        if ids:
            self.key_facts["last_order_id"] = ids[-1]
        return self.turn

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text, "turn": self.turn})

    def facts_text(self):
        return (f"Customer name: {self.key_facts.get('name', 'unknown')}. "
                f"City: {self.key_facts.get('city', 'unknown')}. "
                f"Last order mentioned: {self.key_facts.get('last_order_id', 'none')}.")

    def recall(self, query, k=2, before_turn=None):
        """The k past user turns most similar to the query (cosine similarity), as dicts turn, text, score."""
        q = embed([query], clean=False)[0]
        pool = [v for v in self.vectors if before_turn is None or v["turn"] < before_turn]
        scored = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])} for v in pool]
        return sorted(scored, key=lambda r: -r["score"])[:k]

    def history_for_prompt(self, max_tokens=MAX_CONTEXT_TOKENS):
        """The most recent turns that fit within max_tokens; older turns are left out of this view only."""
        view, used = [], 0
        for t in reversed(self.buffer):
            n = n_tokens(t["text"])
            if used + n > max_tokens:
                break
            view.append(t)
            used += n
        return list(reversed(view))

    def buffer_view_stats(self):
        view = self.history_for_prompt()
        return {"tokens": sum(n_tokens(t["text"]) for t in view), "turns_in_view": len(view),
                "dropped": len(view) < len(self.buffer)}
