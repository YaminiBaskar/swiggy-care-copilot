"""Part D: prompt builder, a deterministic mock LLM, and the grounded answer() pipeline."""
import re

from src.rag import min_score, retrieve

SYSTEM_PROMPT = "prompts/system_prompt.md"
NO_ANSWER = "No policy found for this question."
INSUFFICIENT = "INSUFFICIENT CONTEXT"
MAX_ANSWER_WORDS = 70  # stays under the 80-word limit once the source tag is added


def _system_parts():
    with open(SYSTEM_PROMPT, encoding="utf-8") as f:
        static = f.read()
    head, tail = static.split("### Constraint", 1)
    return head.rstrip(), "### Constraint" + tail


def _chunk_line(c):
    source = c.get("source") or c.get("id")
    text = c.get("body") or c.get("text")
    return f"[{source}] " + " ".join(str(text).split())


def build_prompt(query, chunks, history=None):
    """One prompt string with the labelled sections Goal, Context, Constraint, Format and Example
    (plus History and Question). chunks: dicts with a source tag ('source' or 'id': policy ID or MEMORY)
    and text ('text' or 'body'). An empty chunk list marks the context as insufficient."""
    goal, rest = _system_parts()
    context = "\n".join(_chunk_line(c) for c in chunks) if chunks else INSUFFICIENT
    parts = [goal, "### Context\n" + context]
    if history:
        parts.append("### History\n" + "\n".join(f"{h['role']}: {h['text']}" for h in history))
    parts += [rest.strip(), "### Question\n" + str(query)]
    return "\n\n".join(parts)


def mock_llm(prompt):
    """Deterministic stand-in for an LLM: reads the Context section and answers from its first chunk only,
    ending with that chunk's source tag; returns NO_ANSWER when the context is marked insufficient.
    No network call is made."""
    m = re.search(r"### Context\n(.*?)(?:\n\n### |\Z)", prompt, re.S)
    context = m.group(1).strip() if m else ""
    if not context or context.startswith(INSUFFICIENT):
        return NO_ANSWER
    first = context.splitlines()[0]
    tag_m = re.match(r"\[([^\]]+)\]\s*(.*)", first)
    if not tag_m:
        return NO_ANSWER
    tag, text = tag_m.group(1), tag_m.group(2)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for s in sentences:
        if out and (len(out) >= 2 or len(" ".join(out + [s]).split()) > MAX_ANSWER_WORDS):
            break
        out.append(s)
    words = " ".join(out).split()[:MAX_ANSWER_WORDS]
    return f"{' '.join(words)} [{tag}]"


def answer(query, k=3):
    """Retrieve the top-k policy chunks, check sufficiency with MIN_SCORE on the top-1 score,
    build the prompt and call mock_llm. Returns a dict with the answer and the evidence."""
    hits = retrieve(query, k=k)
    sufficient = bool(hits) and hits[0]["score"] >= min_score()
    prompt = build_prompt(query, hits if sufficient else [])
    return {"answer": mock_llm(prompt), "top_id": hits[0]["id"] if hits else None,
            "top_score": hits[0]["score"] if hits else 0.0, "sufficient": sufficient,
            "sources": [h["id"] for h in hits], "prompt": prompt}
